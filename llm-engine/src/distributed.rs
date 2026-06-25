use llm_hw::partitioner::{
    DistributedPartitioningPlan, DistributedResourcePartitioner, PeerLinkType, PeerNodeProfile,
};
use llm_hw::HardwareProfile;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::thread;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PeerRequest {
    Handshake,
    Execute {
        layer_start: usize,
        layer_end: usize,
        input_activations: Vec<f32>,
        token_id: u32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PeerResponse {
    HandshakeOk {
        profile: HardwareProfile,
        free_vram: u64,
    },
    ExecuteOk {
        output_activations: Vec<f32>,
        token_id: u32,
    },
}

pub struct DistributedCoordinator {
    pub local_profile: HardwareProfile,
    pub peers: Arc<Mutex<Vec<PeerNodeProfile>>>,
    pub peer_addresses: Vec<String>,
    pub partitioning_plan: Option<DistributedPartitioningPlan>,
}

impl DistributedCoordinator {
    pub fn new(peer_addrs: Vec<String>) -> Self {
        Self {
            local_profile: HardwareProfile::probe(),
            peers: Arc::new(Mutex::new(Vec::new())),
            peer_addresses: peer_addrs,
            partitioning_plan: None,
        }
    }

    /// Perform a network handshake with all registered peer addresses to exchange profiles and measure latency.
    pub fn handshake_all(&mut self) -> std::io::Result<()> {
        let mut active_peers = Vec::new();
        for addr in &self.peer_addresses {
            let start = std::time::Instant::now();
            if let Ok(mut stream) = TcpStream::connect(addr) {
                let request = PeerRequest::Handshake;
                let serialized = serde_json::to_string(&request).unwrap() + "\n";
                let _ = stream.write_all(serialized.as_bytes());

                let mut reader = BufReader::new(&stream);
                let mut line = String::new();
                if reader.read_line(&mut line).is_ok() {
                    if let Ok(PeerResponse::HandshakeOk { profile, free_vram }) =
                        serde_json::from_str(&line)
                    {
                        let ping_rtt_sec = start.elapsed().as_secs_f32();

                        let link_type = if ping_rtt_sec < 0.001 {
                            PeerLinkType::Thunderbolt
                        } else if ping_rtt_sec < 0.003 {
                            PeerLinkType::UsbC
                        } else {
                            PeerLinkType::WiFi
                        };

                        active_peers.push(PeerNodeProfile {
                            name: addr.clone(),
                            profile,
                            link_type,
                            ping_rtt_sec,
                            free_vram_bytes: free_vram,
                        });
                    }
                }
            }
        }
        *self.peers.lock().unwrap() = active_peers;
        Ok(())
    }

    /// Register a new peer address (called by auto-discovery callback).
    pub fn add_peer(&mut self, addr: String) {
        if !self.peer_addresses.contains(&addr) {
            self.peer_addresses.push(addr);
        }
    }

    /// Handshake with a single specific peer address (used by auto-discovery).
    pub fn handshake_peer(&mut self, addr: &str) -> std::io::Result<()> {
        let start = std::time::Instant::now();
        let mut stream = TcpStream::connect(addr)?;
        let req = serde_json::to_string(&PeerRequest::Handshake).unwrap() + "\n";
        stream.write_all(req.as_bytes())?;

        let mut reader = BufReader::new(&stream);
        let mut line = String::new();
        reader.read_line(&mut line)?;

        if let Ok(PeerResponse::HandshakeOk { profile, free_vram }) = serde_json::from_str(&line) {
            let ping_rtt_sec = start.elapsed().as_secs_f32();
            let link_type = if ping_rtt_sec < 0.001 {
                PeerLinkType::Thunderbolt
            } else if ping_rtt_sec < 0.003 {
                PeerLinkType::UsbC
            } else {
                PeerLinkType::WiFi
            };
            self.peers.lock().unwrap().push(PeerNodeProfile {
                name: addr.to_string(),
                profile,
                link_type,
                ping_rtt_sec,
                free_vram_bytes: free_vram,
            });
            Ok(())
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "Handshake response invalid",
            ))
        }
    }

    pub fn solve_partitioning(&mut self, num_layers: usize) {
        let peers_guard = self.peers.lock().unwrap();
        let plan = DistributedResourcePartitioner::compute_plan(
            &self.local_profile,
            &peers_guard,
            num_layers,
            &[],
        );
        self.partitioning_plan = Some(plan);
    }

    /// Run forward step using Temporal Pipeline Parallelism (TPP).
    pub fn execute_step(
        &self,
        token_id: u32,
        input_activations: &[f32],
        local_execution_fn: &dyn Fn(usize, usize, &[f32]) -> Vec<f32>,
    ) -> Vec<f32> {
        let plan = match &self.partitioning_plan {
            Some(p) => p,
            None => return local_execution_fn(0, 32, input_activations),
        };

        if plan.use_tensor_parallelism {
            let mut threads = Vec::new();
            let input_vec = input_activations.to_vec();
            let local_result = Arc::new(Mutex::new(local_execution_fn(0, 32, &input_vec)));

            let peers_guard = self.peers.lock().unwrap();
            for peer in peers_guard.iter() {
                let addr = peer.name.clone();
                let input_clone = input_vec.clone();
                let local_res_clone = Arc::clone(&local_result);

                let handle = thread::spawn(move || {
                    if let Ok(mut stream) = TcpStream::connect(&addr) {
                        let request = PeerRequest::Execute {
                            layer_start: 0,
                            layer_end: 32,
                            input_activations: input_clone,
                            token_id,
                        };
                        let serialized = serde_json::to_string(&request).unwrap() + "\n";
                        let _ = stream.write_all(serialized.as_bytes());

                        let mut reader = BufReader::new(&stream);
                        let mut line = String::new();
                        if reader.read_line(&mut line).is_ok() {
                            if let Ok(PeerResponse::ExecuteOk {
                                output_activations, ..
                            }) = serde_json::from_str(&line)
                            {
                                let mut guard = local_res_clone.lock().unwrap();
                                for (idx, val) in output_activations.iter().enumerate() {
                                    if idx < guard.len() {
                                        guard[idx] += val;
                                    }
                                }
                            }
                        }
                    }
                });
                threads.push(handle);
            }

            for handle in threads {
                let _ = handle.join();
            }

            let final_guard = local_result.lock().unwrap();
            final_guard.clone()
        } else {
            let mut current_activations = input_activations.to_vec();

            for alloc in &plan.allocations {
                let layer_start = alloc.layers.start;
                let layer_end = alloc.layers.end;
                if alloc.node_name == "LocalNode" {
                    current_activations =
                        local_execution_fn(layer_start, layer_end, &current_activations);
                } else {
                    let addr = alloc.node_name.clone();
                    let input_clone = current_activations.clone();
                    let (tx, rx) = std::sync::mpsc::channel();

                    thread::spawn(move || {
                        if let Ok(mut stream) = TcpStream::connect(&addr) {
                            let request = PeerRequest::Execute {
                                layer_start,
                                layer_end,
                                input_activations: input_clone,
                                token_id,
                            };
                            let serialized = serde_json::to_string(&request).unwrap() + "\n";
                            let _ = stream.write_all(serialized.as_bytes());

                            let mut reader = BufReader::new(&stream);
                            let mut line = String::new();
                            if reader.read_line(&mut line).is_ok() {
                                if let Ok(PeerResponse::ExecuteOk {
                                    output_activations, ..
                                }) = serde_json::from_str(&line)
                                {
                                    let _ = tx.send(output_activations);
                                    return;
                                }
                            }
                        }
                        tx.send(vec![0.0f32; 10]).unwrap();
                    });

                    current_activations = rx.recv().unwrap_or_else(|_| vec![0.0f32; 10]);
                }
            }

            current_activations
        }
    }
}

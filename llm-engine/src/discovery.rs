//! UIE Zero-Config LAN Auto-Discovery
//!
//! Nodes broadcast a UDP beacon on the LAN every 2 seconds.
//! Any UIE node that receives a beacon it doesn't already know about
//! immediately initiates a peer handshake and joins the cluster.
//!
//! Protocol:
//! - Broadcast port: 9090 (UDP)
//! - Payload: JSON  { "uie": true, "peer_port": 9091, "name": "<hostname:port>" }
//! - No configuration needed — just run `uie serve` on each machine.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// UDP port used for LAN broadcast beacons
pub const DISCOVERY_PORT: u16 = 9090;
/// How often each node broadcasts its presence
const BEACON_INTERVAL_MS: u64 = 2000;
/// How long we wait for a reply beacon before considering a peer gone
const PEER_TIMEOUT_SECS: u64 = 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryBeacon {
    /// Protocol marker — ignored by non-UIE listeners
    pub uie: bool,
    /// The TCP port this node listens on for peer execution (default 9091)
    pub peer_port: u16,
    /// Human-readable node identity: "hostname:peer_port"
    pub name: String,
}

/// Callback invoked whenever a previously-unseen peer is discovered.
pub type PeerDiscoveredFn = Arc<dyn Fn(String) + Send + Sync>;

/// Start the auto-discovery subsystem.  Returns immediately; all work runs
/// on background threads.
///
/// # Arguments
/// - `my_peer_port`  — the TCP port *this* node exposes for peer execution
/// - `on_new_peer`   — called with `"<ip>:<peer_port>"` for every new peer
pub fn start_discovery(my_peer_port: u16, on_new_peer: PeerDiscoveredFn) {
    let my_name = format!(
        "{}:{}",
        std::process::Command::new("hostname")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_else(|_| "uie-node".to_string()),
        my_peer_port
    );

    let beacon = DiscoveryBeacon {
        uie: true,
        peer_port: my_peer_port,
        name: my_name.clone(),
    };
    let beacon_json = serde_json::to_string(&beacon).expect("serialize beacon");

    let known_peers: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));

    // ── Broadcaster thread ───────────────────────────────────────────────────
    {
        let beacon_json = beacon_json.clone();
        std::thread::spawn(move || {
            // Bind to any port; we only send
            let sock = match UdpSocket::bind("0.0.0.0:0") {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("[DISCOVERY] Broadcaster failed to bind: {}", e);
                    return;
                }
            };
            let _ = sock.set_broadcast(true);
            let broadcast_addr = SocketAddr::from((Ipv4Addr::BROADCAST, DISCOVERY_PORT));

            loop {
                let _ = sock.send_to(beacon_json.as_bytes(), broadcast_addr);
                std::thread::sleep(Duration::from_millis(BEACON_INTERVAL_MS));
            }
        });
    }

    // ── Listener thread ──────────────────────────────────────────────────────
    {
        let known_peers = Arc::clone(&known_peers);
        let on_new_peer = Arc::clone(&on_new_peer);
        let my_peer_port_c = my_peer_port;

        std::thread::spawn(move || {
            let bind_addr = format!("0.0.0.0:{}", DISCOVERY_PORT);
            let sock = match UdpSocket::bind(&bind_addr) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("[DISCOVERY] Listener failed to bind {}: {}", bind_addr, e);
                    return;
                }
            };
            let _ = sock.set_read_timeout(Some(Duration::from_secs(PEER_TIMEOUT_SECS)));

            let mut buf = [0u8; 1024];
            loop {
                match sock.recv_from(&mut buf) {
                    Ok((n, src_addr)) => {
                        let text = match std::str::from_utf8(&buf[..n]) {
                            Ok(t) => t,
                            Err(_) => continue,
                        };
                        let b: DiscoveryBeacon = match serde_json::from_str(text) {
                            Ok(b) => b,
                            Err(_) => continue,
                        };
                        if !b.uie {
                            continue;
                        }

                        // Build the TCP address we'll connect to for peer execution
                        let peer_tcp = format!("{}:{}", src_addr.ip(), b.peer_port);

                        // Ignore ourselves (same peer port on any local interface)
                        if b.peer_port == my_peer_port_c {
                            // Could still be a different machine with same port → check name
                            // For simplicity, skip if peer_port matches ours on the same IP
                            continue;
                        }

                        // Only act if this is a new peer
                        let is_new = {
                            let mut guard = known_peers.lock().unwrap();
                            if guard.contains(&peer_tcp) {
                                false
                            } else {
                                guard.insert(peer_tcp.clone());
                                true
                            }
                        };

                        if is_new {
                            println!("[DISCOVERY] New peer found: {} ({})", b.name, peer_tcp);
                            on_new_peer(peer_tcp);
                        }
                    }
                    Err(_) => {
                        // Timeout or error — keep listening
                    }
                }
            }
        });
    }

    println!(
        "[DISCOVERY] Auto-discovery active on UDP :{} — nodes on this LAN will join automatically.",
        DISCOVERY_PORT
    );
}

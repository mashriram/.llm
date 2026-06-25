use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{Device, Tensor};
use std::io;
use std::io::Read;
use std::sync::Arc;

/// Registry of all model weights, keyed by GGUF tensor name.
pub struct WeightMap {
    pub weights: Vec<GgufWeight>,
    pub device: Device,
}

/// A weight loaded from GGUF (stays quantized until used)
pub struct GgufWeight {
    pub name: String,
    pub qtensor: Arc<QTensor>,
    pub device: Device,
}

impl GgufWeight {
    pub fn dequantize(&self) -> io::Result<Tensor> {
        self.qtensor.dequantize(&self.device)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn to_qmatmul(&self) -> io::Result<QMatMul> {
        QMatMul::from_qtensor((*self.qtensor).clone())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn shape(&self) -> &[usize] { self.qtensor.shape() }
}

impl WeightMap {
    pub fn from_gguf<R: Read + io::Seek>(
        ct: &gguf_file::Content,
        reader: &mut R,
        device: &Device,
        tensor_names: &[String],
    ) -> io::Result<Self> {
        let mut weights = Vec::with_capacity(tensor_names.len());
        for name in tensor_names {
            match ct.tensor(reader, name, device) {
                Ok(qt) => {
                    weights.push(GgufWeight {
                        name: name.clone(),
                        qtensor: Arc::new(qt),
                        device: device.clone(),
                    });
                }
                Err(e) => {
                    eprintln!("warn: tensor {name} not in GGUF: {e}");
                }
            }
        }
        Ok(Self { weights, device: device.clone() })
    }

    pub fn get_qt(&self, name: &str) -> Option<Arc<QTensor>> {
        self.weights.iter().find(|w| w.name == name).map(|w| w.qtensor.clone())
    }

    pub fn get_linear(&self, name: &str) -> io::Result<QMatMul> {
        let w = self.get_qt(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{name} not found")))?;
        QMatMul::from_qtensor((*w).clone())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn get_dequantized(&self, name: &str) -> io::Result<Tensor> {
        let w = self.get_qt(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{name} not found")))?;
        w.dequantize(&self.device)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.weights.iter().any(|w| w.name == name)
    }
}

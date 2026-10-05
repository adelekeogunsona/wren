//! The ONNX network: board batches in, policy logits and value logits out.

use std::path::{Path, PathBuf};

use ort::ep;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use shakmaty::Chess;

use crate::encode::{NUM_MOVES, encode_board};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Provider {
    Cuda,
    Cpu,
}

pub struct Network {
    _env: Environment,
    session: Session,
    pieces: Vec<i64>,
    meta: Vec<i64>,
    pub provider: Provider,
}

/// Directory with cuDNN 9: `CUDNN_LIB_DIR`, else the pip package inside the project's `train/.venv`.
fn cudnn_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("CUDNN_LIB_DIR") {
        return Some(PathBuf::from(dir));
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().find_map(|dir| {
        std::fs::read_dir(dir.join("train/.venv/lib")).ok()?.flatten().find_map(|entry| {
            let lib = entry.path().join("site-packages/nvidia/cudnn/lib");
            lib.join("libcudnn.so.9").exists().then_some(lib)
        })
    })
}

fn open(env: &Environment, path: &Path, provider: Provider) -> ort::Result<Session> {
    let mut builder = Session::builder(env)?.with_intra_threads(1)?.with_inter_threads(1)?;
    match provider {
        Provider::Cuda => builder
            .with_execution_providers([ep::CUDA::default().with_tf32(true).build().error_on_failure()])?
            .commit_from_file(path),
        Provider::Cpu => builder.commit_from_file(path),
    }
}

impl Network {
    /// Opens the model on CUDA unless `cpu` is set, falling back to the CPU when CUDA cannot initialise.
    /// CUDA matrix products use TensorFloat-32, which is faster and shifts logits by about 2e-3.
    pub fn load(path: &Path, cpu: bool, max_batch: usize) -> ort::Result<Network> {
        if !cpu
            && let Some(dir) = cudnn_dir()
            && let Err(err) = ep::cuda::preload_dylibs(None, Some(&dir))
        {
            eprintln!("cuDNN preload from {} failed: {err}", dir.display());
        }
        let env = ort::init().build()?;
        let (session, provider) = if cpu {
            (open(&env, path, Provider::Cpu)?, Provider::Cpu)
        } else {
            match open(&env, path, Provider::Cuda) {
                Ok(session) => (session, Provider::Cuda),
                Err(err) => {
                    eprintln!("CUDA unavailable ({err}); using the CPU provider");
                    (open(&env, path, Provider::Cpu)?, Provider::Cpu)
                }
            }
        };
        let mut network = Network {
            _env: env,
            session,
            pieces: vec![0; max_batch * 64],
            meta: vec![0; max_batch * 2],
            provider,
        };
        network.warm_up(max_batch)?;
        Ok(network)
    }

    fn warm_up(&mut self, max_batch: usize) -> ort::Result<()> {
        let start = [Chess::default()];
        self.evaluate(&start, &mut |_, _, _| {})?;
        let batch = vec![Chess::default(); max_batch];
        self.evaluate(&batch, &mut |_, _, _| {})
    }

    /// Runs the network on the positions and calls `visit(index, policy_logits, value_logit)` for each one.
    pub fn evaluate(&mut self, positions: &[Chess], visit: &mut dyn FnMut(usize, &[f32], f32)) -> ort::Result<()> {
        let n = positions.len();
        if self.pieces.len() < n * 64 {
            self.pieces.resize(n * 64, 0);
            self.meta.resize(n * 2, 0);
        }
        for (i, pos) in positions.iter().enumerate() {
            let encoded = encode_board(pos);
            self.pieces[i * 64..(i + 1) * 64].copy_from_slice(&encoded.pieces);
            self.meta[i * 2] = encoded.castling;
            self.meta[i * 2 + 1] = encoded.ep;
        }
        let pieces = TensorRef::from_array_view(([n, 64], &self.pieces[..n * 64]))?;
        let meta = TensorRef::from_array_view(([n, 2], &self.meta[..n * 2]))?;
        let outputs = self.session.run(ort::inputs!["pieces" => pieces, "meta" => meta])?;
        let (_, policy) = outputs["policy"].try_extract_tensor::<f32>()?;
        let (_, value) = outputs["value"].try_extract_tensor::<f32>()?;
        for i in 0..n {
            visit(i, &policy[i * NUM_MOVES..(i + 1) * NUM_MOVES], value[i]);
        }
        Ok(())
    }
}

mod encode;
mod network;
mod search;
mod uci;

use std::path::PathBuf;
use std::process::ExitCode;

use network::Network;
use search::{Params, Search};
use uci::Engine;

const USAGE: &str =
    "usage: wren --model <path.onnx> [--nodes N] [--batch B] [--cpu]";
const MAX_BATCH: usize = 4096;

struct Options {
    model: PathBuf,
    nodes: u64,
    batch: usize,
    cpu: bool,
}

fn parse_args() -> Result<Options, String> {
    let mut model = None;
    let mut options = Options { model: PathBuf::new(), nodes: 0, batch: Params::default().batch, cpu: false };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match flag.as_str() {
            "--model" => model = Some(PathBuf::from(value("--model")?)),
            "--nodes" => options.nodes = value("--nodes")?.parse().map_err(|_| "--nodes needs a number")?,
            "--batch" => options.batch = value("--batch")?.parse().map_err(|_| "--batch needs a number")?,
            "--cpu" => options.cpu = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    options.model = model.ok_or("--model is required")?;
    options.batch = options.batch.clamp(1, MAX_BATCH);
    Ok(options)
}

fn run(options: &Options) -> Result<(), String> {
    let network = Network::load(&options.model, options.cpu, options.batch).map_err(|e| e.to_string())?;
    eprintln!("network provider: {:?}", network.provider);
    let search = Search::new(network, Params { batch: options.batch, ..Params::default() });
    Engine::new(search, options.nodes).run().map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let options = match parse_args() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

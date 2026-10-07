// Wren on one CPU core: a Web Worker that runs the int8 model with ONNX Runtime Web on a single WASM thread.
// The page starts several of these and hands each a MessagePort to engine.js, which splits each batch between them.

const ORT_DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

let ort = null;
let session = null;
let queue = Promise.resolve();

async function init(model) {
  ort = await import(`${ORT_DIST}ort.wasm.bundle.min.mjs`);
  ort.env.wasm.wasmPaths = ORT_DIST;
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3 });
}

async function run({ count, pieces, meta }) {
  const outputs = await session.run({
    pieces: new ort.Tensor('int64', pieces, [count, 64]),
    meta: new ort.Tensor('int64', meta, [count, 2]),
  });
  return { policy: outputs['policy'].data, value: outputs['value'].data };
}

// Messages are handled one at a time because a session runs one batch at a time.
function serve(port) {
  port.onmessage = ({ data }) => {
    queue = queue.then(async () => {
      try {
        if (data.type === 'init') {
          await init(data.model);
          port.postMessage({ id: data.id });
        } else {
          const { policy, value } = await run(data);
          port.postMessage({ id: data.id, policy, value });
        }
      } catch (error) {
        port.postMessage({ id: data.id, error: error instanceof Error ? error.message : String(error) });
      }
    });
  };
}

self.onmessage = ({ data, ports }) => {
  if (data.type === 'connect') serve(ports[0]);
};

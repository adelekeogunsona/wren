// Main-thread handle to the engine worker (engine.js) and the CPU network workers it asks for.

export class EngineClient {
  worker = new Worker('engine.js', { type: 'module' });
  load = null;
  current = null;
  nextId = 1;
  constructor() {
    this.worker.onmessage = (event) => this.receive(event.data);
    this.worker.onerror = (event) => this.fail(new Error(event.message || 'The engine worker stopped unexpectedly.'));
  }
  send(message) {
    this.worker.postMessage(message);
  }
  /** Starts the CPU network workers here, since some browsers block workers inside workers, and links each one to the engine. */
  startCpuWorkers(count) {
    const ports = Array.from({ length: count }, () => {
      const channel = new MessageChannel();
      const worker = new Worker('cpu.js', { type: 'module' });
      worker.onerror = (event) => this.fail(new Error(event.message || 'A CPU network worker stopped unexpectedly.'));
      worker.postMessage({ type: 'connect' }, [channel.port1]);
      return channel.port2;
    });
    this.worker.postMessage({ type: 'cpu-ports', ports }, ports);
  }
  fail(error) {
    this.load?.reject(error);
    this.load = null;
    this.current?.reject(error);
    this.current = null;
  }
  receive(message) {
    switch (message.type) {
      case 'progress':
        this.load?.onProgress(message.loaded, message.total);
        break;
      case 'preparing':
        this.load?.onPreparing();
        break;
      case 'cpu-workers':
        this.startCpuWorkers(message.count);
        break;
      case 'ready':
        this.load?.resolve(message.backend);
        this.load = null;
        break;
      case 'error':
        this.fail(new Error(message.message));
        break;
      case 'info':
        if (this.current?.id === message.id)
          this.current.onInfo(message.info);
        break;
      case 'result':
        if (this.current?.id === message.id) {
          this.current.resolve(message.result);
          this.current = null;
        }
        break;
      case 'failure':
        if (this.current?.id === message.id) {
          this.current.reject(new Error(message.message));
          this.current = null;
        }
        break;
    }
  }
  start(models, listener) {
    return new Promise((resolve, reject) => {
      this.load = { ...listener, resolve, reject };
      this.send({ type: 'init', models });
    });
  }
  /** Resolves with the engine's move, or with null when the request is cancelled. */
  think(moves, mode, onInfo) {
    this.cancel();
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.current = { id, onInfo, resolve, reject };
      this.send({ type: 'think', id, moves, mode });
    });
  }
  cancel() {
    if (this.current === null)
      return;
    this.current.resolve(null);
    this.current = null;
    this.send({ type: 'stop' });
  }
  reset() {
    this.cancel();
    this.send({ type: 'reset' });
  }
}

// Record the public WebGPU solver's initial uploads without a browser or GPU.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, join, sep } from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const revision = '066488d6752472e4efab89bbd7416d9d69a192f5';
if (process.argv.length !== 4) throw Error('usage: node capture_colored_packing.mjs <steel-webgpu checkout> <output directory>');
const source = resolve(process.argv[2]);
const output = resolve(process.argv[3]);
const git = (...args) => execFileSync('git', ['-C', source, ...args], { encoding: 'utf8' }).trim();
if (git('rev-parse', 'HEAD') !== revision || git('status', '--porcelain', '--', 'assets/scenes', 'packages/steel-webgpu/src')) {
  throw Error('use a clean steel-webgpu checkout at ' + revision);
}
const { Sim, loadScene } = await import(pathToFileURL(join(source, 'packages/steel-webgpu/src/sim.js')));
const assets = join(source, 'assets/scenes');
if (output === source || output.startsWith(source + sep)) throw Error('place captured buffers outside the source checkout');
mkdirSync(output, { recursive: true });
if (readdirSync(output).length) throw Error('capture into an empty directory to keep one revision per reference');
globalThis.GPUBufferUsage = { COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
globalThis.GPUShaderStage = { COMPUTE: 4 };
globalThis.fetch = async url => {
  const path = fileURLToPath(url);
  if (!resolve(path).startsWith(assets + '/')) throw Error('unexpected fetch ' + path);
  return new Response(readFileSync(path));
};
let scenes = 0, coldVariants = 0, totalWrites = 0;
// Capture every initialization write, including zero-only allocations. Files store initialized
// bytes padded to the actual WebGPU size; absent files mean the whole allocation starts at zero.
function capture(scene, dest) {
  const allocations = new Map();
  const writes = [];
  const device = {
    // Apple Metal-3 adapter limits used by the reference run.
    features: new Set(['core-features-and-limits', 'subgroups', 'timestamp-query']),
    limits: { maxComputeInvocationsPerWorkgroup: 1024, maxComputeWorkgroupStorageSize: 32768 },
    adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 32 },
    createQuerySet: () => ({}),
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createComputePipeline: () => ({}),
    createBindGroup: () => ({}),
    createBuffer({ label, size }) {
      const buffer = { label, size };
      allocations.set(buffer, null);
      return buffer;
    },
    queue: {
      writeBuffer(buffer, offset, input, dataOffset, size) {
        if (!allocations.has(buffer) || dataOffset != null || size != null) throw Error('unrecorded write signature');
        const data = ArrayBuffer.isView(input)
          ? Buffer.from(input.buffer, input.byteOffset, input.byteLength)
          : Buffer.from(input);
        if (offset + data.length > buffer.size) throw Error('out-of-bounds buffer write');
        let bytes = allocations.get(buffer);
        if (bytes === null && data.some(value => value !== 0)) {
          bytes = Buffer.alloc(buffer.size);
          allocations.set(buffer, bytes);
        }
        if (bytes !== null) data.copy(bytes, offset);
        writes.push([buffer.label ?? 'uniform', offset, data.length]);
      },
    },
  };
  const sim = new Sim(device, scene);
  sim.writeParams(0, 0);
  const uniform = allocations.get(sim.params[0].buf);
  const f32 = index => uniform.readFloatLE(4 * index);
  const u32 = index => uniform.readUInt32LE(4 * index);
  mkdirSync(dest, { recursive: true });
  writeFileSync(join(dest, 'uniform.bin'), uniform);
  const buffers = {};
  for (const [label, buffer] of Object.entries(sim.buffers)) {
    if (label !== buffer.label || !allocations.has(buffer)) throw Error('unknown buffer ' + label);
    const contents = allocations.get(buffer);
    const entry = { size: buffer.size };
    if (contents?.some(value => value !== 0)) {
      entry.file = label + '.bin';
      writeFileSync(join(dest, entry.file), contents);
    }
    buffers[label] = entry;
  }
  const manifest = {
    revision, constants: sim.C, buffers, uniformFile: 'uniform.bin',
    params: {
      baumgarte: f32(6), maxDepenetration: f32(7), warmScale: f32(13), targetFrames: u32(14),
      driven: u32(15), integralCount: u32(16), regularization: f32(17),
    },
    substeps: sim.opts.substeps, iterations: sim.opts.iterations, writes,
  };
  if (Object.values(sim.C).some(value => !Number.isFinite(value))) throw Error('non-numeric constants ' + dest);
  writeFileSync(join(dest, 'manifest.json'), JSON.stringify(manifest, null, 2));
  totalWrites += writes.length;
}
for (const name of readdirSync(assets).sort()) {
  const folder = join(assets, name);
  if (!existsSync(join(folder, 'scene.json'))) continue;
  const scene = await loadScene(pathToFileURL(folder).href);
  capture(scene, join(output, name));
  scenes++;
  if (scene.json.solver?.contact_warmstart && scene.json.shapes.some(s => s.torsion_radius > 0)) {
    // Newton's articulated torsion requires cold contacts. Keep the untouched WebGPU capture too.
    const solver = { ...scene.json.solver, contact_warmstart: false };
    capture({ ...scene, json: { ...scene.json, solver } }, join(output, name, 'cold-contacts'));
    coldVariants++;
  }
}
console.log('captured', scenes, 'authored scenes,', coldVariants, 'cold-contact variants and', totalWrites, 'initial writes, no GPU dispatch');

# Gobot SceneBundle Viewer (Offline `gobot.viz.v1`)

Standalone browser viewer for verified Gobot Scene Bundle v1 physics scenes (`React + TypeScript + Vite + imperative Three.js`).

## Key Invariants

- **Authoritative runtime poses**: Static `viz_scene.v1.json` supplies topology, collision geometry, local shape transforms, cameras, attachment pads, and terrain boxes only. Initial (`tick=0`) and dynamic display poses come strictly from `SceneBundleRuntime.get_observation()`; the 3D scene remains hidden until the first valid runtime frame is applied.
- **Lossless 64-bit values**: `stable_id`, `host_monotonic_ns`, `tick`, `frame_seq`, `state_epoch`, `episode`, and `overload_break_count` are transmitted as canonical decimal strings to prevent JavaScript IEEE-754 precision loss above $2^{53} - 1$.
- **Single coordinate boundary**: All data remains in SI right-handed Z-up with `wxyz` quaternions; a single root rotation (`worldRoot.rotation.x = -PI / 2`) maps Z-up to Three.js Y-up.
- **Zero source-project access**: Mesh payloads are exported solely from `SceneBundleRuntime.get_verified_asset_bytes()` in memory (zero post-verify disk re-reads).

## Quick Start

1. Export an offline sample from any verified Scene Bundle v1 directory:

```bash
PYTHONPATH=python python -m gobot_viz export-offline \
  --bundle /path/to/bundle \
  --out web/bundle_viewer/public/samples/panda \
  --steps 40 --capture-ticks 0,20,40
```

2. Install dependencies, verify, and run locally:

```bash
cd web/bundle_viewer
npm install
npm run typecheck
npm run lint
npm test
npm run build
npm run dev
```

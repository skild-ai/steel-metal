# Viewer

The optional `Viewer/` Swift package fetches [metal-sim-renderer](https://github.com/LuckyIYI/metal-sim-renderer) via SwiftPM (set `METAL_SIM_RENDERER_PATH` to use a local checkout instead). The root simulation package builds independently. [Viewer package manifest](../Viewer/Package.swift)

Run this command from the repository root to open the included arm.

```sh
swift run -c release --package-path Viewer steel-viewer urdf Tests/AssetsTests/Fixtures/two_link_arm.urdf
```

Use `mjcf` or `usd` for MJCF and USDA files, `scene` for a Newton or [steel-webgpu](https://github.com/skild-ai/steel-webgpu/tree/main/assets/scenes) scene folder, or `gallery` for a directory with a scene index (such as `../steel-webgpu/assets/scenes`). Add `--mode colored` to select the colored solver. To capture a frame without opening a window, add `--headless --frames 60 --output frame.png`. [Asset formats](Assets.md) · [Command-line options](../Viewer/Sources/steel-viewer/main.swift)

Space pauses or resumes playback. Right arrow advances one frame, R resets the scene, C resets the camera, and S opens settings. Drag empty space to orbit or a movable body to pull it.

For either a window or headless capture, `--geometry auto|visual|collision` selects the initial view.
Under **Rendering**, **Show collision shapes** displays the enabled colliders in their body or
world frames. The switch starts on when an attachment has multiple convex mesh colliders.
Each convex piece has a stable color and uses the collision hull’s vertices and triangles.
Switching between display modes preserves the simulation clock, mouse spring and camera.

Double-click a part or the ground to select it and open **Object Properties** at the top of the
settings side panel. A single click on empty space or the floor clears the selection. Dragging
still pulls a body or moves the camera. In single-world Colored simulations, adjust the selected
object’s **Friction** slider or type a coefficient and press Return. Changes take effect at the
next contact update and survive a simulation reset. The reset arrow beside the field restores
each collider’s authored friction. The scene's friction combination rule still applies at each contact.
For world-fixed compounds in a scene folder, give the colliders and their visual meshes the
same `object` string. Body-attached colliders are grouped automatically.

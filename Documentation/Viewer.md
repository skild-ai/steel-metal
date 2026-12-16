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

## Scene editor

Double-click **New Scene.command** at the top of the cloned repository in Finder. From Terminal, run the same launcher from the repository root:

```sh
"./New Scene.command"
```

The first launch fetches the renderer and compiles the editor locally with the [Command Line Tools](../README.md#requirements). On an M1, a clean checkout opened its first window in 94 seconds with the renderer already cached. Reopening the same checkout took under half a second. Source, resource, dependency, or toolchain changes trigger an incremental build. The launcher optimizes geometry for robot imports. For simulation benchmarks, use the Release command above.

The editor starts on an empty checkerboard. Choose **Add Object → Table**, **Add Robot → SO-101**, then **Add Object → Cube**. Selecting SO-101 for the first time downloads 15.4 MiB of versioned assets and verifies their checksums. Later sessions reuse the local cache. The bundled **Two-link arm** is available offline from the first launch. [SO-101 model and license](../Viewer/Sources/SteelViewerEditor/Resources/Robots/SO101.md)

- **Place an item.** Click the cube or a link of the robot, then click a surface to place the instance. Clicking it again clears the selection. Drag to orbit and scroll to zoom. To put the cube under the table, click the visible floor between the legs. If the top hides the destination, select the cube, enable **Place on floor through objects**, and click between the legs. A box must clear the legs and underside.
- **Rotate an item.** Select a robot, box or table and choose X, Y or Z under **Rotation**. Drag the slider to turn the instance in the viewport, enter an angle in degrees, or use the quarter-turn buttons. Rotation is applied immediately about the instance’s placement origin. Its placement coordinates stay the same. Items on a rotated table keep their world poses.
- **Adjust an item.** Select a box or robot in the scene or in the list. Enter X, Y and Z in metres. A box's Z position is its bottom height. The box also has three editable dimensions. Choose **Fixed** to anchor the base or **Free** to let it move in the simulation. Click **Apply changes**.
- **Play and restore.** **Play** starts the simulation. **Return to Edit** restores the authored poses, including after dragging an item during playback. **Delete** or the Delete key removes the selected instance. Several copies of a robot or object can coexist.
- **Save and reopen.** **Save As…** (⇧⌘S) writes the authored state to a new folder. The status bar shows **Unapplied changes** while the selected item has pending fields. **Apply changes** updates the scene used by Play and the status becomes **Saved to scene**. The folder indicator shows whether the scene is session-only, matches the last saved folder, or has edits to export. **Open…** (⌘O) restores the editable instances from that folder. Move or share the whole folder. The standard viewer can also play its `scene.json` and `scene.bin` with `steel-viewer scene path/to/folder`. The editor adds `editor.json` and per-instance metadata for imported models. Reopening restores each model’s authored solver settings, including impact and friction modes. If the editor manifest has no solver snapshot, the settings come from the saved scene folder. Scenes that used kinetic flows cannot reproduce that integration method and must be re-imported. **New Scene** (⌘N) starts over on an empty floor after confirmation.

Choose **Add Robot → Import MJCF…** for a fixed-base robot. Keep its XML file and meshes in their expected relative locations. Imported robots appear in the menu for the session. To offer a local robot directly in the menu, pass its XML path after `edit`:

```sh
swift run -c release --package-path Viewer steel-viewer edit path/to/robot.xml
```

### Operating the catalog robots

Choose **Add Robot → SO-101**, then **Play**. The Joint targets panel drives the shoulder, elbow, wrist and gripper within their imported limits. The arm starts with its base mounted. Each slider commands the simulated position servo. **Reset** (R) restores all robots to the scene’s starting state, including the targets shown by the sliders. **Return to Edit** ends the preview and restores the authored scene.

**Add Robot → Unitree G1** loads the 29-DOF model with rigid hands. The first selection fetches about 19 MiB of verified assets, which subsequent sessions reuse. The pelvis is free as authored. An unsupported G1 falls under gravity during playback. To inspect the articulated body with its pelvis mounted, select it, choose **Base → Fixed**, then **Apply changes** before playing. The catalog entry includes the model and its actuators; walking requires a balance controller.

### Extend the menus

To contribute a robot, add its licensed MJCF and any required meshes under [Resources/Robots](../Viewer/Sources/SteelViewerEditor/Resources/Robots) and register the model in [catalog.json](../Viewer/Sources/SteelViewerEditor/Resources/Robots/catalog.json). To add a built-in object, define its geometry as a scene description and register an entry in [EditorCatalog.swift](../Viewer/Sources/SteelViewerEditor/EditorCatalog.swift). The entry inserts an instance using its local origin and footprint. The editor handles listing, picking and deletion for every entry. Follow the project's [asset licensing guidelines](../CONTRIBUTING.md#third-party-code-and-assets).

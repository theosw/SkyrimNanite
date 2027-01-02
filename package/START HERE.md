# SkyrimNanite public beta

Build distant scenery from your own Skyrim mods. The builder creates one
new, inactive Mod Organizer 2 (MO2) mod for the profile you select.

**Keep TexGen and DynDOLOD enabled if you use them.** They provide the
original view for comparison and rollback. Start with a copy of your
profile and a test save.

## First build

1. Steam 1.5.97 and 1.6.1170 have been tested in game. **Experimental support**
   covers Steam 1.6.640, 1.6.1130 and 1.7.104 and GOG 1.6.659 and 1.6.1179.
   Use Windows x64, SKSE64 for your store and game version, the matching
   Address Library, the Microsoft Visual C++ x64 runtime and a Direct3D 11
   graphics card. Install Python 3.10 or newer with Tcl/Tk.
2. Close Skyrim and MO2. Extract the **whole zip** to a writable folder
   outside the game and MO2. Leave several GB free on the output drive.
3. Double-click **Build SkyrimNanite.cmd**. Check the suggested installation,
   profile and Skyrim Data folder. If your Wabbajack list is missing, drag
   its folder onto the launcher or choose **Browse**.
4. Choose **Check setup** and review the notes. Leave **Install as a new
   inactive MO2 mod** checked, then choose **Build cache**. Keep your
   profile unchanged until the builder finishes.
   **Using ENB?** Tick **High detail for ENB** first. It turns on the ENB
   lighting and shadows, and needs a grass cache.
5. Refresh MO2. Disable older SkyrimNanite copies and enable the new
   **SkyrimNanite - your profile** mod. Launch SKSE through MO2.

## Compare and roll back

Load an outdoor save in Tamriel and wait for distant scenery to appear.
Press **Ctrl+Shift+F9** to see your usual distant scenery, including
DynDOLOD if installed. Press it again to return to SkyrimNanite.
**Save first.** Some lists, such as LoreRim, also load your last quicksave
on this shortcut, and unsaved progress is lost.

If anything looks wrong, quit without saving and disable the generated
mod in MO2. Your previous setup stays in place.

## If you get stuck

- **Missing installation or game files** — Pick the folder containing
  `mods` and `profiles`. For Nolvus, pick the instance containing `MODS`.
  The Data folder must contain `Skyrim.esm`.
- **Missing meshes** — Check the listed files and enabled mods. Under
  **More options**, **Allow missing meshes** accepts gaps in the distance.
  LoreRim needs this for 7 missing meshes.
- **CRDW warning** — Refresh the saved file list for this profile after
  changing loose files. See the [beta guide](docs/PUBLIC_BETA_GUIDE.md).
- **Already built or stale** — Choose a new name. Select the previous
  mod in **Reuse earlier mod** to speed up a rebuild.

Keep generated mods private. They contain data from your game and mods.
See the [beta guide](docs/PUBLIC_BETA_GUIDE.md) for compact storage,
rebuilding, logs and limitations, and [third-party notices](docs/THIRD_PARTY.md)
for bundled software.

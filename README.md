![icon-1024.svg](packaging/icon-1024.svg)

# mcraw4vulkan

mcraw4vulkan is a Rust application which focuses on using the GPU to display and process MotionCam RAW
`.mcraw` recordings.

## Public Beta status

This source tree is Beta 0.9.8. Preserve original recordings and validate
outputs before relying on them in a production workflow. Interfaces and package
details may change as Beta feedback is incorporated.

## What mcraw4vulkan does

The primary production path decodes MotionCam RAW video through wgpu's Vulkan
backend. The command-line interface can display clips, mount virtual DNG files,
write PIPE raw-video output, and run the optimizer. A graphical interface built
with SDL2, wgpu, and egui provides Quick Preview, Display, PIPE, DNG, and
optimizer workflows.

## Main features

- Vulkan/wgpu accelerated `.mcraw` decoding, with a CPU parity path available
  as an explicit manual fallback.
- CLI and GUI applications.
- Quick Preview decodes and displays the .mcraw file
- Direct planar `yuv444p12le` PIPE output with TV range, BT.2020 primaries,
  AppleLog transfer, BT.2020 NCL matrix coefficients, and no alpha channel.
  Supported input audio is extracted through the
  existing WAV sidecar path.
- Virtual DNG mounting with the platform's native filesystem adapter.
- Audio playback and virtual audio files where the input and platform support
  them.
- An optimizer that selects between the two supported production payload
  profiles.
- Effortlessly synchronize gyroflow data or separate .gcsv gyroflow data with the video to create a .gyroflow project file that can be used with the Gyroflow OFX plugin

## Supported operating systems

- Linux uses FUSE3 for virtual DNG mounts.
- macOS uses macFUSE FSKit for virtual DNG mounts under `$HOME/mcraw4vulkan`. GPU work follows the
  MoltenVK-compatible Vulkan path.
- Windows uses Projected File System (ProjFS) for virtual DNG mounts.

The adapters share the virtual-filesystem model, but native mount lifecycle and
runtime requirements differ by operating system.

![mcraw-production-pathway.svg](docs/mcraw-production-pathway.svg)

## Runtime requirements

The production decode path requires a working Vulkan loader and driver. SDL2 is
required for the graphical application, display windows, and supported audio
playback. DNG mounting additionally requires FUSE3 on Linux, macFUSE on macOS,
or ProjFS on Windows.

The preflight checker reports the platform capabilities needed by the GUI.
Package-specific runtime details are documented under `packaging/`.

Export of ProRes 4444, ProRes 422, ProRes Proxy, and Gyroflow projects requires FFmpeg to be installed. 

Gyroflow projects also requires Gyroflow to be installed.

## Installation

Build the three release executables from this source tree as described below,
or install them through a platform package that includes `LICENSE`,
`THIRD_PARTY_NOTICES.md`, and its bundled-component license files. Keep
`mcraw4vulkan`, `mcraw4vulkan-gui`, and
`mcraw4vulkan-preflight-check` together so the GUI can resolve its companion
processes.

## Quick start

For a list of commands and examples, run `mcraw4vulkan --help` or read the
[CLI help file](crates/mcraw4vulkan/CLI-HELP.txt).

Display a clip with the default GPU path:

```sh
mcraw4vulkan display FILE.mcraw
```

To use a manually selected MotionCam custom vignette profile:

```sh
mcraw4vulkan display --with-vig-correction --custom-vignette-map profile.json FILE.mcraw
```
Launch the graphical interface through the preflight checker:

```sh
mcraw4vulkan-preflight-check --gui mcraw4vulkan-gui
```

Mount one clip as a virtual DNG and audio directory:


```sh
mcraw4vulkan dng FILE.mcraw
```

Write the direct-YUV byte stream and version-4 metadata beside an output file:

```sh
mcraw4vulkan pipe --output clip.yuv444p12le FILE.mcraw
```

PIPE always encodes **original Apple Log / BT.2020 D65 / BT.2020 NCL / TV
range**, with 12 meaningful bits in little-endian 16-bit planar Y/Cb/Cr lanes
(4:4:4, six storage bytes per pixel). It is an editing encoding, not a
display-ready image. Manually assign **Rec.2020** and **AppleLog** in the editor. Do not select Apple Log 2 or Apple Wide Gamut.


The GUI Pipe Example feeds already encoded pixels to FFmpeg. Linux/Windows
use Vulkan ProRes 4444 profile 4; macOS uses VideoToolbox after
 a required conversion to `p410le` (ten meaningful bits in 16-bit storage). ProRes is lossy.
The examples set `-color_primaries bt2020 -colorspace bt2020nc -color_range tv
-color_trc 2 -movflags +write_colr`. Transfer tag 2 is deliberately unspecified:
it does not automatically identify Apple Log. Neither the sidecar nor the
filename guarantees automatic editor recognition.


### Managed PIPE exports

Select **Pipe Output Folder** in the GUI or save the parent directory from the CLI.
For example, the following commands save a destination and export all recordings
directly inside a source folder.

```sh
mcraw4vulkan pipe --output-location "Editing" --export-folder "Day 1 Shots" 
```

The selected parent must exist. Selection establishes the `mcraw4vulkan` directory
and records its identity in the playlist. If a drive is offline, reconnect it before
exporting to it. Confirm a folder saved by an earlier version by selecting it again.

With this selection, ProRes 4444 and 422 movies
and their JSON sidecars go under `Editing/mcraw4vulkan/exported_movies/`.
Proxy movies and their sidecars go under `Editing/mcraw4vulkan/exported_proxies/`.
On Linux and Windows, Gyroflow projects use `gyroflow_projects/` under the selected
`mcraw4vulkan/` directory. On macOS, Gyroflow projects always go under
`$HOME/mcraw4vulkan/gyroflow_projects/`, regardless of the selected parent.
The default parent is the user's home or profile directory.

```powershell
mcraw4vulkan pipe --output-location "Edit Media" --export-proxy "Clips\take.mcraw"
```

### Gyroflow projects

```sh
mcraw4vulkan pipe --gyroflow-project --lensprofile "lens calibration.json" FILE.mcraw
```

The project workflow uses embedded gyro data or a same-stem sibling `.gcsv`.
Choose a Gyroflow lens calibration for the recorded view and geometry. A
descriptive camera or lens mismatch gives a warning for an applicable
explicit selection. Automatic alternatives must match and come from the
selected profile’s directory. Missing motion skips the clip. Capture timing
that cannot be aligned to the output pictures prevents project creation.

FFmpeg and Gyroflow use a temporary analysis movie to compute synchronization.
In the editor, apply the published `.gyroflow` project to a mounted DNG
sequence or PIPE movie with the same frames, order, cadence and geometry.

### PIPE numerical contract

Signed linear correction, demosaic and camera-to-BT.2020 conversion occur
before the component transfer, without the former final half-signal scale.
For each finite BT.2020 component `x`, original Apple Log is:

```text
R0=-0.05641088; Rt=0.01; c=47.28711236
beta=0.00964052; gamma=0.08550479; delta=0.69336945
F(x) = 0                                  x < R0
       c*(x-R0)^2                         R0 <= x < Rt
       gamma*log2(x+beta)+delta            x >= Rt
```

Physical zero encodes near 0.15047645 (neutral Y=783), middle gray `x=0.18`
near 0.48827246 (Y=1967), and `x=5.76` near 0.90956672 (Y=3443).
The physical gray target in a recording is not automatically normalized to
0.18. Components below R0 collapse to R0 after inversion; finite upper
excursions are retained until terminal packing. NaN, infinity and arithmetic
overflow fail the frame. Apple Log and integer packing are not lossless, and
shadow code spacing is not constant throughout the toe.

## DNG mounting

Mount one clip as a virtual DNG and audio directory:

```sh
mcraw4vulkan dng FILE.mcraw
```

The command serves a foreground, per-clip mount under the mcraw4vulkan folder
in the user's home or profile directory. Press Ctrl-C to stop it. Unmount one
clip with `mcraw4vulkan dng unmount FILE.mcraw`, or use
`mcraw4vulkan dng unmount all` for mcraw4vulkan-owned mounts.

macOS uses one owned FSKit mount process per clip. Close applications using mounted DNGs before normal unmount or Quit; busy volumes retain their owner. See [macOS setup and build requirements](packaging/macos/README.txt).

## Optimizer

The optimizer compares the complete `default_chunked64` and `offset_prefetch`
payload profiles using Display and PIPE measurements, applies the production
no-loss and throughput policy, and stores only the selected payload profile.

```sh
mcraw4vulkan optimizer FILE.mcraw
```

Restore the default selection with `mcraw4vulkan optimizer
--restore-defaults`.

## Build from source

The workspace declares Rust 1.87 as its minimum supported Rust version and
selects the stable toolchain with rustfmt and Clippy. Install the native SDL2,
Vulkan, and mount-backend development files required by your operating system,
then run:

```sh
cargo build --release
```

The user-facing executables are written to `target/release/`. Check the
workspace with strict Clippy diagnostics using
`cargo clippy --workspace --all-targets --no-deps -- -D warnings`.

## Beta limitations

- Decoder support is limited to the container and payload encodings implemented
  by this Beta; compatibility with every `.mcraw` recording is not guaranteed.
- The CPU decoder is a parity/manual fallback, not the optimizer-selected
  production default.
- Mount behavior and cleanup details differ across FUSE3, macFUSE, and ProjFS.
- A working platform Vulkan stack is required for the primary decode path.
- Native package installation and first-launch approval behavior depends on the
  operating system and package format.
- FFmpeg is required for automatic output to ProRes-compatible files
- FFmpeg and Gyroflow are required for automatic output to Gyroflow project files

## macOS signing status

Signing and notarization are properties of a particular packaged artifact.
Consult the metadata shipped with that artifact; macOS may require explicit
user approval before the first launch.

## Reporting bugs and support

Report reproducible problems through
[GitHub Issues](https://github.com/nate808-gh/mcraw4vulkan/issues). Include the
operating system, command or GUI workflow, and non-sensitive diagnostic output.

## License

Copyright (C) 2026 nate808-gh

mcraw4vulkan is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version (`GPL-3.0-or-later`). See `LICENSE`.

Third-party components retain their upstream licenses. See
`THIRD_PARTY_NOTICES.md` and `licenses/`.

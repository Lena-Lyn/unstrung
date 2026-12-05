# Third-Party Assets Attribution

All bundled 3D and environment assets under `public/assets/` are released under the **CC0 1.0 Universal (Public Domain Dedication)** license.

## 1. Concert Grand Piano 3D Model
- **Local File**: `public/assets/models/concert_grand_cc0.glb`
- **Original Asset**: `grand-piano-open-lid.glb`
- **Source**: Innerscene 3D Parts Library (CC0)
- **License**: CC0 1.0 Universal (Public Domain Dedication)
- **Details**: 778-mesh concert grand piano assembly including bent rim, open lid, prop stick, music desk, fallboard, cast-iron harp plate, Sitka spruce soundboard, 214 steel and copper strings, tuning/hitch pins, brass casters, 3 pedals (`Pedal 1`–`Pedal 3`), and 88 individually named MIDI keys (`Key 01 white MIDI 21`–`Key 88 white MIDI 108`).

## 2. HDR Environment Maps (IBL)
- **Concert Hall HDRI (Grand Piano)**: `public/assets/env/mirrored_hall_2k.hdr` (2048×1024, Poly Haven `mirrored_hall`, CC0)
- **Studio Softbox HDRI (Unified Instrument)**: `public/assets/env/studio_small_09_1k.hdr` (1024×512, Poly Haven `studio_small_09`, CC0)
- **Usage**: Converted at runtime via `RGBELoader` and `THREE.PMREMGenerator` for physically based studio softbox reflections on glossy dark-walnut piano lacquer, brushed champagne gold, smoked sapphire glass, and concert grand hardware.

## 3. PBR Surface Texture Sets (CC0)
- **Black Walnut Veneer**: `public/assets/textures/black_walnut_{diff,nor_gl,rough}_1k.jpg` (Poly Haven `black_walnut_veneer_02`, CC0) — dark-graded beneath clearcoat piano lacquer on the sculpted instrument chassis.
- **Natural Cleft Slate Slab**: `public/assets/textures/slate_slab_{diff,nor_gl,rough}_1k.jpg` (derived from Poly Haven `rock_face_03`, CC0, charcoal slate color grade) — used for the studio desk surface beneath the instrument.

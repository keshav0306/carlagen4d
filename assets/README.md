# Background assets

The background agents place the GLB models listed in `carlagen4d/assets.json`, which refers to them as
`../assets/<file>.glb`, i.e. this directory. The models are not part of the repository; put the GLB files here.

## Procedurally generated (30 files)

Built from primitives by our scripts in `tools/` (Blender 4.1, `BLENDER_BIN`), with the seeds used for the
released `assets.json`:

```bash
$BLENDER_BIN --background --python tools/gen_buildings.py -- \
    --out-dir assets --manifest tools/generated_manifest.json \
    --residential 6 --commercial 6 --industrial 4 --seed 7
$BLENDER_BIN --background --python tools/gen_vegetation.py -- \
    --out-dir assets --manifest tools/vegetation_manifest.json \
    --trees 6 --bushes 4 --grass 4 --seed 11
```

These produce the `proc_*.glb` files. `assets.json` already contains their entries; to add new models, run
`tools/ingest_glb.py` (see its docstring).

## Third-party models from Sketchfab (10 files)

Download each model in glTF/GLB format from its page and save it here under the file name in the first column.
Multi-object downloads can be flattened with `tools/clean_glb.py` (removes cameras/lights, joins meshes,
puts the base at the origin). These models belong to their authors and are used under the licences listed.

| File | Model | Author | Licence |
|---|---|---|---|
| `chicago_buildings.glb` | [Chicago buildings](https://sketchfab.com/3d-models/chicago-buildings-950b3d8a998c41ecb06e6ba85da3e1f6) | [99.Miles](https://sketchfab.com/Mazen220) | CC-BY-4.0 |
| `city_building.glb` | [City building](https://sketchfab.com/3d-models/city-building-91be0da96a9a4734a5a1408fce387159) | [fabirbige](https://sketchfab.com/fabirbige) | CC-BY-4.0 |
| `coconut_tree_low_poly.glb` | [Coconut Tree Low poly](https://sketchfab.com/3d-models/coconut-tree-low-poly-8c5d6b661b2f4c37834d87cd187eb907) | [Pixel_Monster](https://sketchfab.com/ar.jethin) | CC-BY-4.0 |
| `industrial_building.glb` | [industrial building](https://sketchfab.com/3d-models/industrial-building-770acf6b0da74af397f748d95141f8be) | [spicybamer](https://sketchfab.com/smitecraft.swe) | CC-BY-4.0 |
| `nyc_bronx_buildings.glb` | [NYC Bronx Buildings](https://sketchfab.com/3d-models/nyc-bronx-buildings-9092600d1d9b46b7881746d44d8bfc58) | [99.Miles](https://sketchfab.com/Mazen220) | CC-BY-4.0 |
| `oak_tree.glb` | [Oak tree](https://sketchfab.com/3d-models/oak-tree-6468dd4d3eb240ef902b9057d9913606) | [evolveduk](https://sketchfab.com/evolveduk) | CC-BY-4.0 |
| `post_office_v5.glb` | [Post_office_v5](https://sketchfab.com/3d-models/post-office-v5-ce35b00ab84c4f15862910b3ecb77161) | [Martin Mikulić](https://sketchfab.com/martin_mikulic) | CC-BY-NC-4.0 |
| `stylized_pine.glb` | [Stylized Pine](https://sketchfab.com/3d-models/stylized-pine-8a654cc7f8394416b8148f3de488453e) | [BiscuitEater](https://sketchfab.com/div.andromeda) | CC-BY-4.0 |
| `textured_building_with_interior.glb` | [Textured Building with Interior](https://sketchfab.com/3d-models/textured-building-with-interior-8308fcecc38b466f90076af215c52c8e) | [Lodgelus](https://sketchfab.com/lodgelus) | CC-BY-4.0 |
| `tree_low_poly.glb` | [Tree low poly](https://sketchfab.com/3d-models/tree-low-poly-3a2daad746e2426dab0586feb6b97be2) | [Low poly 3d Models](https://sketchfab.com/lowpoly3dmodels) | CC-BY-4.0 |

## Models without a recorded source (3 files)

- `5_storey_residential_building.glb`
- `apartment_mod_z_base.glb`
- `residential_family_house.glb`

TODO: add the source link and licence for these models.

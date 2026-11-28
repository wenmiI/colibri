# Inkling-2 on Vulkan with more experts than the card holds: the host pool on

RX 9060 XT 16 GB (RADV, Mesa 26.2.5, PCIe 4.0 x16), Ryzen 7 7800X3D (`OMP_NUM_THREADS=8`), 32 GB.
unsloth Inkling-2-Mini UD-Q4_K_XL: 2464 of its 3072 experts on the card, 608 left.
`COLI_VK_STAGED=1`, otherwise default settings.

## What decode did

The dense chain runs a decode step's experts in its frame only for a layer whose experts are
all on the card (vk_dmoe.h). With 608 experts left, every layer lacks some, so all 48 layer
passes of a token ended the frame for the host (`0 layer steps' experts in the frame`), although
the card served 99.6-99.8% of the routed experts. Q4 decoded at 12 tok/s on a short answer, where
UD-Q3_K_XL (every expert on the card) decodes at 42.

The tier's host pool counts as the card for that rule, but Inkling-2 keeps it off. That default
comes from Inkling-2-Small (62 GB of RAM, a 24 GB card), where the pool could not hold the
experts the card left and the RAM it took from the expert cache cost more than it gained.

## Three parts, measured apart

`matrix.sh`: Q4, a 256-token code answer, greedy, one run each:

| | decode |
|---|---|
| dev, the pool off (the default; `ab.sh`, 512 tokens) | 11.6-13.5 tok/s |
| the pool on, its blocks the process's imported pages (the default form) | 10.44 tok/s |
| the pool on, the driver's memory, without the sizing fix (dev's binary) | 19.62 tok/s, 59 experts refused |
| the pool on, the driver's memory, the sizing fix | **32.48 tok/s** |

- **The pool's size.** A pool short of every expert counted its experts at the average room
  (4.9 MiB), but four of Q4's layers are of other types (8.8 MiB rooms). The pool took 3.00 GiB
  for 608 experts and refused 50-59 of those layers' experts, which were then in neither place,
  so those layers never ran in the frame. The change counts the limit in the largest room, as far
  as the RAM the pool was sized from goes (blocks come as experts do): 608 experts, 3.3 GiB used.
- **Its memory.** The imported pages are for the hybrid steps' CPU reads (cached memory). SiTU has
  no hybrid steps, so the CPU never reads them, and the card read them at a third of the speed of
  the driver's own memory.
- **The CPU's hybrid steps.** A local build with SiTU in the hybrid steps (not in this change) lost
  here every way: 21.5 tok/s with the driver's memory, about 3 with imported pages. Its device
  profile had 15.0 of 20.5 s waiting for the host, about 1.9 ms a step, also on the many steps
  whose token routed nothing to the pool.

## A/B at default settings

`ab.sh`: a fresh `coli serve --ctx 24576` per run on a fresh copy of one `.coli_usage` history, a
warm-up, a 512-token code answer, then the 8K needle (8021 tokens, thinking on, greedy); dev and
the change interleaved, three rounds; medians:

| | dev | this change |
|---|---|---|
| code answer, decode | 12.34 tok/s | **31.91 tok/s** |
| 8K needle, prefill | 111.61 s | 110.02 s |
| 8K needle, decode | 10.28 tok/s | **20.38 tok/s** |
| needle | 5/5, 5/5, 5/5 | 5/5, 5/5, 5/5 |
| lowest MemAvailable | 2.4-5.8 GiB | 4.0-4.7 GiB |

The RAM: the pool's 3.3 GiB, while the expert cache, which gives up the copies of what the card
and the pool hold first, stays mostly empty.

With the pool, Q4's texts are the same in all three runs (dev's needle answer differs in each,
`raw.txt`). On UD-Q3_K_XL every expert fits the card and no pool is made: the greedy code and
needle texts are byte-identical to dev's, 41.85 against 41.84 tok/s.

Samples in `manifest-code.json` and `manifest-needle.json`.

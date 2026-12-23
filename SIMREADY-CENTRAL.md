# How to get your products into NVIDIA's SimReady Central

SimReady Central is NVIDIA's catalog of 3D models for Isaac Sim and Omniverse. Equipment makers can list their own products there. This page says what it
takes, and where most attempts stop. It is written by [Mint](https://mint.gg/made-to-order?ref=github-simready-central), not by NVIDIA.

**Where it comes from.** We read all 135 public [requests and submissions](https://huggingface.co/datasets/nvidia/simready-central-library/discussions) up to
December 23, 2026, and took 32 objects of this repository through the same tools. All 32 pass NVIDIA's validator and 753 of 768 tests of its
benchmark ([object by object](https://huggingface.co/datasets/mintgg/simready-assets/blob/main/nvidia_benchmark.md)). They are on [Hugging Face](https://huggingface.co/datasets/mintgg/simready-assets), not in NVIDIA's catalog.

| In those discussions | |
|---|---|
| Requests to take part | 62, of which 21 approved |
| Closed by a robot because of one line | 19 |
| Closed because the company was not verified, or the account belonged to no company | 12 |
| Time to approval, since November 24 | median 16 hours, longest 11 days |
| Submissions by companies since November 24 | 49, of which 20 accepted, 21 closed, 8 still open |
| From a company's first submission on Hugging Face to its first acceptance there | median 2.6 days, longest 13 days |
| Companies with nothing accepted there yet | 6 of 18 |

Submissions have gone to Hugging Face since November 24. The ones companies sent in on GitHub before are not in these numbers, and NVIDIA's own and a university's are left out.

## 1. Get in

1. **Create an organization for your company on Hugging Face**, and add the account you will use to it. A personal account alone is declined.
2. **Get it verified.** In the organization's settings, under Account, set your e-mail domain. The page then shows a "Verified" badge. In December, companies
   without it were told to get it first.
3. **Ask for access** on the page of [nvidia/simready-central-library](https://huggingface.co/datasets/nvidia/simready-central-library), then open a discussion there.
   Title it `Collaborator request:` and your company's name, and send these lines. After `Namespace:` write only the name of your organization, with nothing else on
   that line: no brackets, no link, no bold type. A robot reads it, and 19 requests ended there.

   ```text
   Organization: Example Pumps Inc.
   Namespace: example-pumps
   Intended dataset URL (or planned namespace/dataset name): https://huggingface.co/datasets/example-pumps/simready-assets
   Asset types and brief description: OpenUSD models of three pumps and a control cabinet, with collision shapes, masses and a door that opens.
   Intended simulation use case: Layout planning and robot inspection in Isaac Sim.
   ```
4. **Answer NVIDIA's e-mail** from your company address. It goes to the address of the Hugging Face account.

Once you are in, NVIDIA's own guide opens to you in that dataset: `docs/oem-asset-submission-guide.md` and `docs/acceptance-criteria.md`. They are the last word, not this page.

NVIDIA takes companies that sell equipment, and companies whose product makes such models.

## 2. Build a model that passes

The tools check a lot, but people decide. This is what their reviewers sent back:

| What was wrong | What to do |
|---|---|
| Parts collided or fell apart when the simulation started, or the model failed the drop test. The most frequent reason | Give every joint its collision filter, leave gaps between moving parts, drop it once in Isaac Sim and watch |
| The origin was not at the middle of the base (`VG.025`) | 0,0,0 belongs in the centre of the surface the product stands on, and the root prim should have no translation of its own |
| It did not look like the real product | CAD exports often give every part the same plastic look. Set metal and roughness per part, take colours from product photos, add labels and dials, use finer meshes on round parts |
| Several separate things were one solid body | A box with a lid, or a stack, needs one body for each part |
| A path such as `C:\Users\...` was inside the USD file | Use relative paths, then search the files for your user name |
| Folder names had dots, or were numbers nobody can read | `centrifugal_pump_dn50` is good |
| The picture had a grey background | Black is wanted for the main thumbnail. This one is only a warning |

![The same fire extinguisher twice: on the left in flat colours with an empty label and an empty gauge, on the right with shiny red enamel, a printed label and a dial](examples/cad-or-product.webp)

*The same model twice. Left: one plastic finish, empty label, empty gauge, as CAD exports often arrive. Right: each part has its own finish, and the label and the dial are there.*

If your kind of equipment is missing from the list in NVIDIA's AIF-Entity profile, validation fails with `AM.007`. Say so in your notes: reviewers have treated it as a gap in the list, not as a fault of the model.

## 3. Run NVIDIA's own pipeline

One command checks, tests and packs a model. You need Linux or Windows and an NVIDIA RTX card.

```text
my_pump/
  simready_usd/
    my_pump.usda                              the file people open
    payload/                                  geometry and physics
    textures/
    .thumbs/256x256/my_pump.usda.png          on black, also my_pump.usda_light.png and my_pump.usda_transparent.png
```

```bash
export SIMREADY_ENGINES_TOML=$PWD/engines.toml OMNI_KIT_ACCEPT_EULA=YES
simready-manage --project-config project_config.toml submit my_pump \
  --hf-dataset example-pumps/simready-assets --profile Robotics-Prop --profile-version 5.0.0 --license CC-BY-4.0
```

It validates, then starts Isaac Sim twice, once with PhysX and once with Newton, and runs about 15 tests in each: it looks at the model from all sides, drops it, puts it on a slope, moves
every joint, and checks its labels. Then it packs the files and uploads them to your dataset.

Install the tools in one Python 3.12 environment (NVIDIA's list is in [its repository](https://github.com/NVIDIA-Omniverse/simready-central)) and Isaac Sim in another one. This is `engines.toml`:

```toml
[kit.isaac_sim]
executable_path = "/path/to/isaac-env/bin/isaacsim"
python_executable = "/path/to/isaac-env/bin/python"
version = "6.2.0.0"
tags = ["isaac", "kit"]
runtime = "PhysX"

[kit.isaac_sim_newton]
executable_path = "/path/to/isaac-env/bin/isaacsim"
python_executable = "/path/to/isaac-env/bin/python"
version = "6.2.0.0"
tags = ["isaac", "kit"]
runtime = "Newton"
experience = "isaacsim.exp.full.newton"
```

**What cost us time**

- *"Kit did not emit engine_ready within 300.0s".* On a new machine Isaac Sim compiles shaders for longer than the tool waits. It tries again by itself. Let one model finish alone: only an
  engine that ends normally keeps its shaders. After that, a start takes about a minute.
- *Isaac Sim 6.3* did not work for us, because it brings its own copy of the rules. 6.1 and 6.2 do.
- *Several models at once.* Two runs cannot share one shader cache: the second compiles everything again and misses the limit. Give each run its own home folder with a copy of the warm `~/.cache/ov`.
  Every model starts two simulators, so watch the memory too, about 8 GB for each model.
- *As root*, for example in a container, set `OMNI_KIT_ALLOW_ROOT=1`.
- *"Driver/library version mismatch".* Ubuntu had updated the NVIDIA driver in the middle of a run. Restart, and switch automatic updates off.

## 4. Send it in

A submission is a pull request on NVIDIA's dataset that changes one file, `submissions/<namespace>/<dataset>`. `simready-manage submit` writes it. If you do it by hand, its robot stops these:

- no `Signed-off-by: Name <address>` line in the commit's description
- files a package may not hold. The `.wrapp` file from the packing step is one: `simready-manage` leaves it out, a plain `hf upload` does not
- a licence in the dataset's card that differs from the one in the packages
- lines out of order: keep all lines of one commit together, sorted by folder name
- a link without `/resolve/` and the full 40-character commit: `.../resolve/<commit>/<model>/com.nvidia.simready.packaging.json`
- anything changed outside `submissions/`

The licence is your choice, but NVIDIA's reviewers note that distribution in China and in Isaac Sim's own browser needs a standard permissive one such as CC BY 4.0.

**Before you send it,** run NVIDIA's automatic package check. Its reviewers post the result under most submissions they accept. Put the lines of your submission into `lines.txt`. The first command
downloads your public packages, the second writes PASS or FAIL for each into `result.md`:

```bash
simready-manage --project-config project_config.toml pull --from-file lines.txt --workspace ./review
simready-manage --project-config project_config.toml verify --workspace ./review --save-comment result.md
```

It repeats no test. It checks that no file is missing or changed, that your validation report passes, and that a benchmark report is there. A failed benchmark test does not change the result, but
reviewers see it, so explain it in your notes. PASS is not the decision: five submissions got it for every package and were still closed after a person had looked at the models.

Never remove an old line when you add a new version. People may be using it, and the catalog shows the newest one anyway.

## Or hand it over

Mint makes these packages from CAD files, drawings or photos: a model that looks like the product, parts that move and stop as they should, masses from your data sheet, the thumbnails, NVIDIA's validation
and benchmark results, and the text for the pull request. Our AI agents build them, and tests decide. You send it in from your own account, because NVIDIA accepts products only from the company itself. If a
reviewer sends something back, we repair it. NVIDIA alone decides what it lists.

$2,500 a month for up to 25 models. Cancel any time, and get a full refund if you reject the first delivery. [See the plan](https://mint.gg/made-to-order?ref=github-simready-central#plans) or write to hello@mint.gg.

---

Something out of date here? [Open an issue](https://github.com/mintdotgg/mint-simulator-objects/issues). CC0, copy what helps you. SimReady, Isaac Sim and Omniverse are NVIDIA's names.

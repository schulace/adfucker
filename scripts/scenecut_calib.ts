// How the scene-cut detector (crates/track/src/cut.rs) agrees with ffmpeg's scene score.
//
// scripts/scenecut_probe.sh <videos dir> <probe dir> (GPU) first, then:
// bun run scripts/scenecut_calib.ts <probe dir> <videos dir> [min_change=30] [min_jump=20]
//   <probe dir>/<stem>.raw     cut_probe's raw output (scripts/scenecut_probe.sh)
//   <videos dir>/<stem>.scene  ffmpeg scene score per frame (select='gte(scene,0)',metadata=print)
// Labels: scene >= 0.4 a cut, < 0.1 the same shot, between: unsure (listed, for a visual check).
// Re-applies the rule from the raw block MADs, so other thresholds can be tried without the GPU.
import { readdirSync, readFileSync } from "fs";
import { join } from "path";

const [probeDir, vidDir, a, b] = process.argv.slice(2);
if (!probeDir || !vidDir) {
  console.error("usage: bun run scripts/scenecut_calib.ts <probe dir> <videos dir> [min_change] [min_jump]");
  process.exit(2);
}
const minChange = Number(a ?? 30), minJump = Number(b ?? 20);
let tot = { cuts: 0, found: 0, same: 0, falseCuts: 0, unsure: 0, unsureCut: 0 };
const misses: string[] = [], falses: string[] = [], unsure: string[] = [];
for (const file of readdirSync(probeDir).filter((f) => f.endsWith(".raw")).sort()) {
  const v = file.slice(0, -4);
  const scene = readFileSync(join(vidDir, v + ".scene"), "utf8").split("\n").map(Number);
  let prev: number | null = null;
  const t = { cuts: 0, found: 0, same: 0, falseCuts: 0, unsure: 0, unsureCut: 0 };
  for (const l of readFileSync(join(probeDir, file), "utf8").split("\n").filter(Boolean)) {
    const f = Number(l.split(" ")[0]);
    const mads = l.split("| ")[1].split(" ").map((s) => Number(s.split(",")[0]));
    const change = mads.reduce((x, y) => x + y, 0) / mads.length;
    const cut = prev !== null && change >= minChange && change - prev >= minJump;
    prev = change;
    const s = scene[f] ?? 0;
    if (s >= 0.4) {
      t.cuts++;
      if (cut) t.found++;
      else misses.push(`${v}@${f}(change ${change.toFixed(0)}, scene ${s.toFixed(2)})`);
    } else if (s < 0.1) {
      t.same++;
      if (cut) { t.falseCuts++; falses.push(`${v}@${f}(change ${change.toFixed(0)}, scene ${s.toFixed(3)})`); }
    } else {
      t.unsure++;
      if (cut) { t.unsureCut++; unsure.push(`${v}@${f}(scene ${s.toFixed(2)})`); }
    }
  }
  console.log(`video=${v} cuts=${t.cuts} found=${t.found} same_shot_steps=${t.same} false_cuts=${t.falseCuts} unsure_steps=${t.unsure} unsure_called_cut=${t.unsureCut}`);
  for (const k of Object.keys(tot) as (keyof typeof tot)[]) tot[k] += t[k];
}
console.log(`total cuts=${tot.cuts} found=${tot.found} recall=${(tot.found / tot.cuts).toFixed(3)} same_shot_steps=${tot.same} false_cuts=${tot.falseCuts} unsure_steps=${tot.unsure} unsure_called_cut=${tot.unsureCut}`);
if (misses.length) console.log("missed: " + misses.join(" "));
if (falses.length) console.log("false cuts: " + falses.join(" "));
if (unsure.length) console.log("unsure, called cut: " + unsure.join(" "));

// Stale masks after scene cuts: how long masks of tracks that existed before a cut keep being
// drawn after it (the flow lock carrying a logo that the cut removed).
//
// bun run scripts/scenecut_stale.ts <run dir> <videos dir> [window s = 2]
//   <run dir>/<stem>/detections.jsonl  (brandmask run2 on <videos dir>/<stem>.mp4)
//   <videos dir>/<stem>.cuts           (cut times in seconds, ffmpeg scene > 0.4)
//   <videos dir>/<stem>.fps            (native frame rate)
// Prints key=value lines per video and a total.
import { readdirSync, existsSync, readFileSync } from "fs";
import { join } from "path";

const [runDir, vidDir, winArg] = process.argv.slice(2);
if (!runDir || !vidDir) {
  console.error("usage: bun run scripts/scenecut_stale.ts <run dir> <videos dir> [window s]");
  process.exit(2);
}
const win = Number(winArg ?? 2);

type Rec = { frame: number; track_id: number; action: string; source: string; brand: string };
let tot = { cuts: 0, staleCuts: 0, staleFrames: 0, staleMasks: 0, flowMasks: 0, maxDur: 0 };
for (const f of readdirSync(vidDir).filter((f) => f.endsWith(".cuts")).sort()) {
  const stem = f.slice(0, -5);
  const det = join(runDir, stem, "detections.jsonl");
  if (!existsSync(det)) continue;
  const fps = Number(readFileSync(join(vidDir, stem + ".fps"), "utf8"));
  const cuts = readFileSync(join(vidDir, f), "utf8").split(/\s+/).filter(Boolean).map((t) => Math.round(Number(t) * fps));
  const recs: Rec[] = readFileSync(det, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const firstSeen = new Map<number, number>();
  const byFrame = new Map<number, Rec[]>();
  for (const r of recs) {
    if (!firstSeen.has(r.track_id) || firstSeen.get(r.track_id)! > r.frame) firstSeen.set(r.track_id, r.frame);
    if (r.action !== "mask") continue;
    if (!byFrame.has(r.frame)) byFrame.set(r.frame, []);
    byFrame.get(r.frame)!.push(r);
  }
  const w = Math.round(win * fps);
  let v = { cuts: cuts.length, staleCuts: 0, staleFrames: 0, staleMasks: 0, flowMasks: 0, maxDur: 0 };
  const durs: string[] = [];
  cuts.forEach((c, i) => {
    // Up to the next cut (or the window), whichever is first.
    const end = Math.min(c + w, cuts[i + 1] ?? Infinity);
    let last = -1;
    for (let fr = c; fr < end; fr++) {
      const stale = (byFrame.get(fr) ?? []).filter((r) => firstSeen.get(r.track_id)! < c);
      if (stale.length) {
        v.staleFrames++;
        v.staleMasks += stale.length;
        v.flowMasks += stale.filter((r) => r.source === "flow").length;
        last = fr;
      }
    }
    if (last >= 0) {
      v.staleCuts++;
      const d = (last - c + 1) / fps;
      v.maxDur = Math.max(v.maxDur, d);
      durs.push(`${c}:${d.toFixed(2)}s`);
    }
  });
  console.log(`video=${stem} cuts=${v.cuts} stale_cuts=${v.staleCuts} stale_frames=${v.staleFrames} stale_masks=${v.staleMasks} stale_flow_masks=${v.flowMasks} max_stale_s=${v.maxDur.toFixed(2)} ${durs.join(" ")}`);
  for (const k of Object.keys(tot) as (keyof typeof tot)[]) tot[k] = k === "maxDur" ? Math.max(tot[k], v[k]) : tot[k] + v[k];
}
console.log(`total cuts=${tot.cuts} stale_cuts=${tot.staleCuts} stale_frames=${tot.staleFrames} stale_masks=${tot.staleMasks} stale_flow_masks=${tot.flowMasks} max_stale_s=${tot.maxDur.toFixed(2)}`);

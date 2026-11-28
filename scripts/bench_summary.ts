// The commit-message block of a scripts/bench.sh run: the hardware line and, per Chrome run
// (resolution x frame-time target), the end-to-end frame time and the engine's stage times.
// bun run scripts/bench_summary.ts <bench out dir>
//
// Hardware line, one per machine, always spelled the same:
//   Hardware: cpu="<OS CPU model name>" chrome_gpu="<WebGPU adapter vendor architecture>"
// (names trimmed, inner whitespace collapsed; "unknown" when a part could not be read).
// Stage times are ms per call (the engine's in-page StageTimer): segment includes the flow and
// the scene-cut check queued beside the segmenter; classify only counts frames that classified.
import { existsSync, readFileSync } from "fs";
import { spawnSync } from "child_process";
import { join } from "path";

const dir = process.argv[2];
if (!dir) { console.error("usage: bun run scripts/bench_summary.ts <bench out dir>"); process.exit(2); }
const clean = (s: string | undefined) => (s ?? "").replace(/\s+/g, " ").trim() || "unknown";
const run = (cmd: string, args: string[]) => { const r = spawnSync(cmd, args, { encoding: "utf8" }); return r.status === 0 ? r.stdout : ""; };

function cpuName(): string {
  if (process.platform === "win32") return clean(run("powershell", ["-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"]));
  if (process.platform === "darwin") return clean(run("sysctl", ["-n", "machdep.cpu.brand_string"]));
  return clean(readFileSync("/proc/cpuinfo", "utf8").match(/^model name\s*:\s*(.*)$/m)?.[1]);
}

const ca = join(dir, "chrome_adapter.json");
const chrome = existsSync(ca) ? (() => { const i = JSON.parse(readFileSync(ca, "utf8")); return [i.vendor, i.architecture].filter(Boolean).join(" "); })() : "";
console.log("Bench (scripts/bench.sh, extension in Chrome):");
console.log(`  Hardware: cpu="${cpuName()}" chrome_gpu="${clean(chrome)}"`);
const rows = JSON.parse(readFileSync(join(dir, "perf.json"), "utf8"));
const f = (x: number) => (x >= 1 ? x.toFixed(2) : x.toFixed(3));
for (const r of rows) {
  const stages = Object.keys(r).filter((k) => k.endsWith("_ms") && !["mean_ms", "ema_ms", "max_ms", "target_ms"].includes(k)).sort();
  console.log(`  ${r.res} @${r.target_ms} ms target: e2e mean ${r.mean_ms.toFixed(2)} ms/frame (max ${r.max_ms.toFixed(1)}), dropped ${r.dropped_pct.toFixed(1)}%, flow-only ${r.flow_only}/${r.processed}, classify budget ${r.budget}`);
  console.log(`    stages, ms: ${stages.map((k) => `${k.slice(0, -3)} ${f(r[k])}`).join(", ")}`);
}

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import * as fs from "node:fs";
import * as path from "node:path";

const WT = process.env.LOOP_WORKTREE || "";
const STATE = process.env.LOOP_STATE || "";
const ROOT = process.env.LOOP_ROOT || "";
const PROTECTED = (process.env.LOOP_PROTECTED || "").split(",").filter(Boolean);
const NONCE = process.env.LOOP_GUARD_NONCE || "";

// 只读命令白名单之外的"写向主树"一律拦：把 worktree/state 路径先抠掉，再看是否还提到主树根。
const WRITEISH = /\b(sed\s+-i|tee|cp|mv|install|rsync|dd|truncate|touch|mkdir|rm|ln|chmod|chown|patch|shred)\b/;
const REDIRECT = /(>|>>)/;
const DANGEROUS = [
  /\brm\s+(-rf?|--recursive)/i,
  /\bsudo\b/i,
  /\bgit\s+(push|commit|tag|update-ref|worktree|reset|clean|checkout|branch|merge|rebase|stash|apply|am)\b/i,
  /\b(shutdown|reboot|mkfs|mount|umount)\b/i,
  /\bchmod\b.*777/i,
  /\bdd\s+if=/i,
  />\s*\/dev\/sd/i,
  /\bln\s+(-s|-sfn|--symbolic)\b.*\bdata\b/i,
  /\b(pkill|killall|kill)\b/i,
  /\b(setsid|nohup)\b/i,
  /\b(curl|wget)\b/i,
  /\b(pip|pip3|apt|apt-get|systemctl|service)\b/i,
  /\bpython[0-9.]*\s+-c\b[\s\S]*\b(open|write|unlink|remove|rmtree|system)\b/i,
];

function scrub(cmd: string): string {
  let s = cmd;
  if (WT) s = s.split(WT).join("<WT>");
  if (STATE) s = s.split(STATE).join("<STATE>");
  return s;
}

export default function (pi: ExtensionAPI) {
  if (STATE && NONCE) {
    try {
      fs.writeFileSync(path.join(STATE, ".guard-nonce"), NONCE);
    } catch (e) {
      console.error("GUARD_NONCE_WRITE_FAILED");
    }
  }
  console.error("GUARD_LOADED");
  pi.on("tool_call", async (event) => {
    const name = event.toolName;
    const input: any = event.input || {};
    if (name === "bash") {
      const cmd = String(input.command || "");
      if (DANGEROUS.some((p) => p.test(cmd))) {
        return { block: true, reason: "blocked by loop guard (dangerous command)" };
      }
      const s = scrub(cmd);
      if (ROOT && s.includes(ROOT) && (WRITEISH.test(s) || REDIRECT.test(s))) {
        return { block: true, reason: "blocked by loop guard (write towards the main tree)" };
      }
      return undefined;
    }
    if (name === "write" || name === "edit") {
      const p = String(input.path || input.file_path || "");
      const abs = path.resolve(p.startsWith("/") ? p : path.join(WT || ".", p));
      const okWt = WT ? abs === WT || abs.startsWith(WT + path.sep) : false;
      const okState = STATE ? abs === STATE || abs.startsWith(STATE + path.sep) : false;
      // Both allowed roots live inside .runtime. Compare with checkout-relative paths.
      const rel = path.relative(WT, abs);
      if (okWt && PROTECTED.some((x) => rel === x.replace(/\/$/, "") ||
          (x.endsWith("/") && rel.startsWith(x)))) {
        return { block: true, reason: "protected path" };
      }
      if (!(okWt || okState)) {
        return { block: true, reason: "write outside worktree/state" };
      }
      return undefined;
    }
    return undefined;
  });
}

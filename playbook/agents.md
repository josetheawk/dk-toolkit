# Agents

AI agents draft code. The byte-exact gate and a human review decide what stays.

## Loop

`next` (pick work) → `ctx` (gather context) → edit source → `check` (exact diff?) → `accept` (full hash, commit).
Run one agent per translation unit at a time, so edits never collide.

In `dk`: `./dk next` picks the work and `./dk ctx <fn>` prints the context pack. `./dk unit add` declares a unit (splits + units file + source stub) and proves the re-split build still matches. `./dk check <unit|function>` exits 0 only when functions, data and in-unit layout are exact. `./dk accept <unit>` links it, re-verifies the whole hash, refuses any drop in matched functions, and commits.

Context pack per function: target asm, current diff, machine draft (m2c), owning class and vtable,
already-matched neighbours in the unit, and the relevant headers.

## Ratchets: improvement may never make things worse

- **Progress floor.** Matched functions, linked bytes and linked units are recorded in a committed floor file. Commits below it are refused, and successful commits raise it. Lowering the floor is a human decision with a recorded reason.
- **Forbidden patterns stay at zero** (pointer-plus-offset field access, workaround pragmas). They're checked on the unit's files at every commit.
- **Placeholder debt is measured** (unnamed functions and globals, `Unk` types, offset-named members, slot-named virtuals, pad arrays). Refinement passes pay it down. The floor and the forbidden list keep those gains.
- **Renames update the sources** that reference the old placeholder, so naming work can't silently break a match.
- **Never prove against stale outputs.** Force the split or analysis step to re-run whenever its inputs changed, independent of the build system's dependency records, and periodically build HEAD in a clean worktree (`dk verify-head`) to prove every commit is self-contained.

## Running many agents at once

Verified on a run of about 16 parallel agents against one shared working tree. The worktree model below is tested with racing landers, not yet on a full run.

- **One worktree per agent.** Why: in one shared tree an agent's half-edit breaks everyone's build, and the shared files carry everyone's unfinished work into each commit. Apply:
  - each agent gets its own worktree and branch (`dk worktree add <slice>`), with the original binary copied in (a link lets a build tree delete the real file) and the downloaded tools linked;
  - commits land straight on the shared branch: sync the worktree to the tip (a 3-way merge per path; any conflict refuses the whole sync), verify tip + own delta in a clean tree, then compare-and-swap the branch ref under one lock in the repository's common dir. The loser of a race re-syncs and retries; the last try holds the lock through its verify, so it lands;
  - inside that lock, carry the landed files into any other checkout of the branch (the main one): replace a file still at the old version, merge one with local edits, and refuse the landing if that checkout staged the path or the edits don't merge. Stale copies left there get committed back later and revert the landing.
- **Roles.**
  - A coordinator assigns work and integrates; it matches nothing itself.
  - Sweepers each own one address slice. A unit belongs to the slice its `.text` starts in.
  - Closers take nearly-exact WIP units (about 88% of functions exact or more) to linked.
  - Toolsmiths turn repeated manual work into tested commands.
  - Shared header families (a UI framework, core classes) get one owner. Every layout change goes through that owner, in batches, compared on all includers.
- **Progress counts code bytes.** Point sweepers at big functions they can get exact, not at register-only near misses.
- **Generate every brief** (`dk brief <slice> --role R`) from one rules template, the last report (units with the most open bytes first, their open functions, near-exact blockers) and the slice's notes. Hand-edited briefs drift. Every brief carries the same rules:
  - Commit only through the tool.
  - Iterate on private copies only. Writing another unit's file or a shared header in a search loop breaks everyone else's build.
  - After any edit to a header, a linked unit or a symbol name, run the full link, not just the unit check.
  - Additive header edits are fine: re-read the header just before editing, and commit promptly.
  - Keep going until told to wind down.
- **Cross-unit changes go through the coordinator.** Renames of linked symbols and header retypes are sent as "ready to integrate: files, renames". In a shared tree the coordinator commits the shared working state in one integration (`commit-tools --integrate`). The integration holds back units that fell below their last commit, so agents mid-edit don't block it. Never re-run an integration just to read its error: it commits. In its own worktree an agent lands such a change itself, as one commit after a sync; header layouts still go through their owner.
- **Agents run out of context.** Replace one with a fresh agent that carries the old one's notes, and keep a roster of agent ids. Keep the notes per slice outside the worktrees (they get removed), where the next brief picks them up. Messaging a finished agent restarts it, so send every agent the current roster, and have toolsmiths report "unit X needs Y" to the coordinator instead of to owners.
- **Decide devices once, for everyone.** When an agent asks whether a pragma, `volatile` or dummy layout is acceptable, the answer goes into the project's decision log. Then every brief can cite it.
- **Wind down in order.**
  1. Each agent finishes its current function, commits, and reports what is committed and what is open.
  2. The coordinator runs a final integration and stops any periodic integrator. With worktrees: list them (none may hold uncommitted work), then remove them.
  3. The coordinator exports the toolkit and records the open leads for the next session.

## Working a hard function: the coach loop

A hard function is a near miss the unattended searches left. A cheaper model closes most of them when each step is a named recipe, not a judgement; keep the strongest model for the ones this loop hands back.

1. **Diagnose before editing, with the compiler's own records.** One command (`./dk coach UNIT FN`) puts the function in a class and names the rule that decided: order-only (the allocator's "colour A before B" rules), rows (operands, copies, re-reads), stuck (no order reaches the target: a value is missing or extra), schedule (registers right, rows moved), shape (instruction counts differ). Why: the diff says what differs, the record says which rule decided; a worker that reads only the diff retries declaration orders.
2. **Take the recipes in the printed order, one at a time.** Each recipe is one edit pattern (2-3 variants in one `try --oracle` call) or one capped search command. Why: recipes are ranked by how often they closed a function of that class. Apply: a variant holds only what it changes (a helper or inline alone is merged by name), starts with `// label: <recipe>`, and the `best:` line names the winner by its key.
3. **Count rules and class, never percent.** A step that turns ten rules into one, or `stuck` into `order-only`, is progress even when the percent drops; the last step is often exact. Keep such an edit and diagnose again.
4. **Work one rule at a time: helper and type rules first, declaration order last.** A helper boundary, a parameter type or a variable's identity changes which values exist, so every declaration-order result before it is void.
5. **Stop rules.** Three edits with the same diagnosis, two recipes on a `stuck` or `schedule` function without a class change, or 15 minutes: restore the best source, write the class and rules in the save note, take the next function. A note with the rules is the hand-over to the stronger model.
6. **Every search is capped** in jobs and seconds, and a variant someone compiled before is not compiled again (the attempt memo). Apply: run a recipe's search in the foreground with a shell timeout above its printed `--max-seconds`; it ends with one `result:` line (best key, or nothing found in N compiles).
7. **Changes outside the function body go on a review list** (a helper's signature, a header inline, a prototype), each with the other functions scored before and after.

## Refinement passes

Every few units, revisit your own earlier units and replace placeholders that new evidence explains. Evidence includes:
- Shared headers other agents created.
- RTTI and strings.
- Callers in newly matched code.

Merge duplicate struct definitions into shared headers, and delete obsolete workarounds. Every refinement is re-checked and committed like new work, so it can only keep or raise the match.

## Guard rails

- **Only exact counts.** Why: "close" code hides wrong types and wrong control flow. Apply: instructions and relocations must be identical, then the whole-binary hash must still match.
- **Agents edit only source and headers.** Why: split, symbol and build files define the target, and editing them can fake a match. Apply: those files change only in analysis work, through `dk` commands.
- **Regressions are rejected.** Why: a "fix" that breaks an earlier match is a net loss. Apply: `accept` re-checks the whole build and refuses any drop.
- **Re-score everything after touching a shared header.** Why: the hash covers only linked code, so an edit can quietly break other agents' unlinked work-in-progress or a unit's data score. Apply: a whole-project re-score (`dk check --all`) must report every linked unit exact, and no work-in-progress unit should drop.
- **One commit per accepted match.** Why: easy review and easy revert.

## Naming placeholders

- Unknown virtual methods are `vf<slot>`, because an override must share its base's name. Other unknown functions are `fn_<address>`, and unknown globals keep dtk's `lbl_<address>`.
- Unknown struct members are `m<offset>` (e.g. `m34`), and unknown types are `Unk<Context>` with explicit `pad` arrays. Those are placeholders, not hard-coded offsets; the naming pass replaces them.
- Keep `symbols.txt` in sync with mangled source names using `./dk rename OLD NEW …`, which re-proves the hash.

## Review checklist (reject if any apply)

- Hard-coded struct offsets or casts to `char*` + offset where a field belongs.
- Register-forcing tricks, dummy variables, dummy functions placed to force a layout, or reordered statements with no source-level reason.
- Assembly for code the compiler produced. Assembly is right only where the original was hand-written assembly (instructions or register use the compiler never emits; the platform notes list them), written as a whole `asm` function the way the original was.
- Invented names presented as real. Use placeholders unless there's evidence.
- Magic constants that have a symbolic meaning available (enum, define, sizeof).
- Copy-paste duplicates of an existing inline or helper.

## Large functions cheaply: write the whole unit at once

Measured over one night on a second game: about 400 more exact functions, most of a unit's functions at 85-100% on the first compile. One 5 KB function went from asm to 99% in a few dozen compiles, most of them scripted grids.

1. Print the unit's asm in a compact form (one line per block run, labels renumbered, prologue and epilogue dropped, constants and strings decoded beside it) and read it once, whole. Reading function by function costs more and hides the shared helpers.
2. Before writing, list what repeats: accessors, sprintf-and-draw lines, slot selection, cleanup. Each repeat becomes one inline helper, and the classes go into one shared header.
3. Write every function of the unit in one file and compile. Do not polish a function before all exist: literal order, inlining and layout depend on the others.
4. Read the differing rows of all functions together. A row that appears in several is one shared cause (a field offset, an accessor's form, a missing flag); fix those first. One wrong field offset held back about twenty functions.
5. Try only small grids after that (2-5 spellings of one helper), then a declaration-order search over the unit.
6. Stop at registers: when `dk coach` says spill or stuck, save the near miss with its note and take the next unit.

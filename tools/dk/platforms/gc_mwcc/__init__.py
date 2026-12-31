"""GameCube / Wii with Metrowerks CodeWarrior, built through decomp-toolkit."""

from . import acceptcmd, analyze, assets, inlinecost, climbcmd, closecmd, closedata, cardcmd, coachcmd, ctxcmd, diffcmd, doctorcmd, nightcmd, systemscmd, gencmd, helpercmd, inlinescmd, llmagent, llmdata, llmgrind, llmtrain, llmtry, lorafix, matchcmds, portcmd, prunecmd, regions, regs, renamecmd, reorder, route, schedcmd, siblings, trycmd, savecmd, stalecmd, symbolcmd, unitcmd
from .firstdiff import first_diff
from .freshness import after_config_sync, ensure_split_fresh as prebuild
from .matchcmds import link_queue, brief_near, ready_units, cached_ready, print_ready
from .gate import frozen_definitions, frozen_keys as frozen_functions
from .units import declared_sources
from .usagehooks import USAGE_LANDING, USAGE_SEARCH, usage_fields


def status_lines(cfg) -> list[str]:
    """`dk status`: the standing hand-fix replay score (`close --fixes`), once a full run has recorded it."""
    line = closecmd.score_line(cfg)
    out = [line] if line else []
    ready = cached_ready(cfg)
    if ready:                                   # first: these link with one command and no work
        out = [f"ready to link: {len(ready)} unit(s) scored MATCH and are not linked (cached; `./dk next --ready` "
               f"refreshes): " + ", ".join(r["source"].removeprefix("src/") for r in ready[:6])
               + (" ..." if len(ready) > 6 else "")] + out
    return out


def status_ready_hint(cfg) -> str:
    """The command `dk status` ends on when nothing is broken: link the ready units first."""
    return "accept --ready" if cached_ready(cfg) else "next"

COMMANDS = [analyze.COMMAND, unitcmd.COMMAND, assets.COMMAND, matchcmds.CHECK, diffcmd.COMMAND, matchcmds.SEARCH, acceptcmd.COMMAND, ctxcmd.COMMAND, inlinescmd.COMMAND, siblings.COMMAND, inlinecost.COMMAND, gencmd.COMMAND, regs.COMMAND, regions.COMMAND, closecmd.COMMAND, climbcmd.COMMAND, helpercmd.COMMAND, closedata.COMMAND, reorder.COMMAND, prunecmd.COMMAND, trycmd.COMMAND, llmtry.TRY, lorafix.COMMAND, llmtry.BENCH, llmgrind.GRIND, llmgrind.REVIEW, llmgrind.LAND, llmagent.COMMAND, llmdata.COMMAND, llmtrain.COMMAND, route.COMMAND, schedcmd.COMMAND, portcmd.COMMAND, renamecmd.COMMAND, stalecmd.COMMAND, savecmd.COMMAND, symbolcmd.COMMAND, doctorcmd.COMMAND, nightcmd.COMMAND, cardcmd.COMMAND, coachcmd.COMMAND, systemscmd.COMMAND]

# `dk worktree add` runs these dk commands in a new worktree after it builds (caches other commands read)
WORKTREE_SETUP = (("analyze", "rtti"),)

__all__ = ["COMMANDS", "WORKTREE_SETUP", "after_config_sync", "brief_near", "declared_sources", "first_diff", "frozen_definitions", "frozen_functions", "link_queue", "prebuild", "ready_units", "cached_ready", "print_ready", "status_ready_hint", "status_lines", "USAGE_LANDING", "USAGE_SEARCH", "usage_fields"]

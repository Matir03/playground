import { useCallback, useEffect, useMemo, useState, type CSSProperties } from "react";
import { engineClientFor } from "./lib/client";
import { ShortcutProvider, useShortcuts } from "./lib/shortcuts";
import { getUrlParam, onUrlChange, setUrlParams } from "./lib/urlState";
import { Connect4Board } from "./games/connect4/Board";
import { Go9Board } from "./games/go9/Board";
import { AmazonsBoard } from "./games/amazons/Board";
import { HexBoard } from "./games/hex/Board";
import { MinionsBoard, gameStateFromHex } from "./games/minions/Board";
import { isValidStateHex } from "./games/minions/boardModel";
import { LatticePanel } from "./games/minions/LatticePanel";
import { Recordings } from "./games/minions/Recordings";
import { Trees } from "./games/minions/Trees";
import { Explorer } from "./games/minions/Explorer";
import { ErrorBoundary, ShortcutHelpButton, ShortcutHelpModal } from "./games/minions/InspectorHud";

// Engines are reached under same-origin proxy paths (see vite.config.ts), so the
// whole app works behind one origin without CORS.
const GAMES = [
  {
    id: "connect4", label: "Connect 4", engineUrl: "/c4", playable: true,
    blurb: "Play a human or the built-in perfect solver. The Rust engine enforces the rules and plays optimally for engine seats.",
    start: "cargo run --bin connect4-engine -- serve",
  },
  {
    id: "go9", label: "Go 9×9", engineUrl: "/go9", playable: true,
    blurb: "Play a human or the self-play net. The engine enforces ko / suicide / area scoring; the NN seat plays via the reification MCTS over the embedded net.",
    start: "go9-engine serve --model-local nn=<checkpoint>",
  },
  {
    id: "amazons", label: "Amazons", engineUrl: "/a", playable: true,
    blurb: "Play a human or the self-play net (gen71) on the standard 10×10 board. Pick a queen, its destination, then where to shoot the arrow; the NN seat plays via MCTS over the embedded net.",
    start: "amazons-engine serve --model-local nn=<checkpoint> --cuda",
  },
  {
    id: "hex", label: "Hex 13×13", engineUrl: "/hex", playable: true,
    blurb: "Black connects top↕bottom, White left↔right; first to link their two edges wins, and there are no draws. The engine seat plays the placeholder mover for now — there is no Hex net yet. Swap rule off.",
    start: "hex-engine serve --addr 127.0.0.1:7104",
  },
  {
    id: "minions", label: "Minions (simplified)", engineUrl: "/mi", playable: true,
    blurb:
      "Matir03/minions on a 7×7 or 10×10 hex board — the size is read off the engine's state at runtime — with zombies, skeletons, serpents, wargs and ghosts always buyable and no generaling. " +
      "Kill the enemy necromancer, hold 4 of 6 graveyards (8 of 10 on 10×10) at the end of your opponent's turn, or lead on net worth at the 30-turn cap. " +
      "Each turn is an attack phase then a spawn phase. Seats: human, greedy heuristic, net-guided search, or the lattice step search, " +
      "with live analysis; recorded matches, saved self-play trees and the training-data explorer are on the menu below.",
    start: "minions-engine serve --addr 127.0.0.1:7105",
  },
  { id: "arimaa", label: "Arimaa", engineUrl: "/ar", playable: false, blurb: "", start: "" },
] as const;

type Game = (typeof GAMES)[number];
type GameId = Game["id"];

type EngineHealth =
  | { status: "unknown" }
  | { status: "ok"; version: string }
  | { status: "error"; message: string };

// One client per playable engine, created once.
const clients: Partial<Record<GameId, ReturnType<typeof engineClientFor>>> = {
  connect4: engineClientFor("/c4"),
  go9: engineClientFor("/go9"),
  amazons: engineClientFor("/a"),
  hex: engineClientFor("/hex"),
  minions: engineClientFor("/mi"),
};

// ── routing ─────────────────────────────────────────────────────────────────

/** The app's one view, mirrored in the URL: `?view=play&game=minions`,
 *  `?view=recordings`, `?view=trees`, `?view=explorer`; no `view` is the menu.
 *  Recordings, trees and the explorer are static data rather than engines, so
 *  they are sibling views and not `GAMES` entries (which get health-checked
 *  and given a client). */
type Route =
  | { view: "menu" }
  | { view: "play"; game: GameId }
  | { view: "recordings" }
  | { view: "trees" }
  | { view: "explorer" }
  | { view: "embed-lattice"; searchId: number | null; stateHex: string | null };

function readRoute(): Route {
  if (getUrlParam("embed") === "lattice") {
    const rawSearch = getUrlParam("search");
    const parsed = rawSearch ? Number(rawSearch) : NaN;
    const searchId = Number.isInteger(parsed) && parsed > 0 ? parsed : null;
    const rawState = getUrlParam("state")?.trim() ?? "";
    const stateHex = isValidStateHex(rawState) ? rawState : null;
    return { view: "embed-lattice", searchId, stateHex };
  }
  const view = getUrlParam("view");
  switch (view) {
    case "play": {
      const id = getUrlParam("game");
      const g = GAMES.find((x) => x.id === id && x.playable);
      return g ? { view: "play", game: g.id } : { view: "menu" };
    }
    case "recordings":
    case "trees":
    case "explorer":
      return { view };
    default:
      return { view: "menu" };
  }
}

const routeKey = (r: Route) =>
  r.view === "play"
    ? `play:${r.game}`
    : r.view === "embed-lattice"
      ? `embed-lattice:${r.searchId ?? ""}:${r.stateHex ?? ""}`
      : r.view;

/** Push a new view; other views' URL state is dropped, so Back restores it. */
function navigate(r: Route) {
  if (r.view === "menu") setUrlParams({}, { clearOthers: true });
  else if (r.view === "embed-lattice")
    setUrlParams(
      { embed: "lattice", search: r.searchId ? String(r.searchId) : null, state: r.stateHex },
      { clearOthers: true },
    );
  else setUrlParams({ view: r.view, game: r.view === "play" ? r.game : null }, { clearOthers: true });
}

function useRoute(): Route {
  const [route, setRoute] = useState<Route>(readRoute);
  // Children rewrite their own URL params constantly; only a different route re-renders the shell.
  useEffect(
    () =>
      onUrlChange(() => {
        const next = readRoute();
        setRoute((prev) => (routeKey(prev) === routeKey(next) ? prev : next));
      }),
    [],
  );
  return route;
}

// ── app ─────────────────────────────────────────────────────────────────────

export function App() {
  return (
    <ShortcutProvider>
      <ErrorBoundary title="The playground hit an unexpected error." onBack={() => navigate({ view: "menu" })} backLabel="Menu">
        <AppShell />
      </ErrorBoundary>
    </ShortcutProvider>
  );
}

function AppShell() {
  const route = useRoute();
  const [helpOpen, setHelpOpen] = useState(false);
  const [healths, setHealths] = useState<Record<string, EngineHealth>>(() =>
    Object.fromEntries(GAMES.map((g) => [g.id, { status: "unknown" }])),
  );

  const activeGameId = route.view === "play" ? route.game : null;

  useEffect(() => {
    const targets =
      route.view === "menu"
        ? GAMES
        : activeGameId
          ? GAMES.filter((g) => g.id === activeGameId)
          : [];
    if (targets.length === 0) return;
    let mounted = true;
    for (const g of targets) {
      const client = clients[g.id];
      if (!client) continue;
      (async () => {
        let h: EngineHealth;
        try {
          const resp = await client.health({});
          h = { status: "ok", version: resp.version };
        } catch (e) {
          h = { status: "error", message: (e as Error).message };
        }
        if (mounted) setHealths((prev) => ({ ...prev, [g.id]: h }));
      })();
    }
    return () => {
      mounted = false;
    };
  }, [route.view, activeGameId]);

  const goMenu = useCallback(() => navigate({ view: "menu" }), []);
  const closeHelp = useCallback(() => setHelpOpen(false), []);

  useShortcuts([
    {
      key: "?",
      description: "Show help & keyboard shortcuts",
      group: "General",
      handler: () => setHelpOpen((v) => !v),
    },
  ]);

  const game = route.view === "play" ? GAMES.find((g) => g.id === route.game) ?? null : null;
  const wide = route.view !== "menu";
  const openHelp = useCallback(() => setHelpOpen(true), []);
  const embedStateHex = route.view === "embed-lattice" ? route.stateHex : null;
  const embedState = useMemo(() => (embedStateHex ? gameStateFromHex(embedStateHex) : null), [embedStateHex]);

  if (route.view === "embed-lattice") {
    return (
      <main className="app-shell--embed">
        <ErrorBoundary resetKey={routeKey(route)}>
          <LatticePanel
            key={routeKey(route)}
            state={embedState}
            initialSearchId={route.searchId}
            initialStateHex={route.stateHex}
          />
        </ErrorBoundary>
        <ShortcutHelpModal open={helpOpen} onClose={closeHelp} />
      </main>
    );
  }

  return (
    // Wider while a view is open: a board with an analysis panel beside it
    // does not fit in the menu's width, and wrapping the panel underneath puts
    // the board off screen exactly when the panel is driving it.
    <main className={wide ? "app-shell app-shell--wide" : "app-shell"}>
      {wide && !game && (
        <div style={{ display: "flex", justifyContent: "flex-end", alignItems: "center", marginBottom: "0.35rem" }}>
          <ShortcutHelpButton onClick={openHelp} />
        </div>
      )}
      <ErrorBoundary resetKey={routeKey(route)} onBack={goMenu} backLabel="Menu">
        {route.view === "explorer" ? (
          <Explorer onBack={goMenu} />
        ) : route.view === "recordings" ? (
          <Recordings onBack={goMenu} />
        ) : route.view === "trees" ? (
          <Trees onBack={goMenu} />
        ) : game ? (
          <GameView game={game} health={healths[game.id]} onBack={goMenu} onHelp={openHelp} />
        ) : (
          <Menu
            healths={healths}
            onPick={(id) => navigate({ view: "play", game: id })}
            onRecordings={() => navigate({ view: "recordings" })}
            onTrees={() => navigate({ view: "trees" })}
            onExplorer={() => navigate({ view: "explorer" })}
            onHelp={openHelp}
          />
        )}
      </ErrorBoundary>
      <ShortcutHelpModal open={helpOpen} onClose={closeHelp} />
    </main>
  );
}

// ── menu ────────────────────────────────────────────────────────────────────

const CARD: CSSProperties = {
  display: "block",
  width: "100%",
  textAlign: "left",
  cursor: "pointer",
  font: "inherit",
};
const BLURB: CSSProperties = { color: "var(--text-muted)", fontSize: "0.9rem", marginTop: 4 };

function Menu({
  healths,
  onPick,
  onRecordings,
  onTrees,
  onExplorer,
  onHelp,
}: {
  healths: Record<string, EngineHealth>;
  onPick: (id: GameId) => void;
  onRecordings: () => void;
  onTrees: () => void;
  onExplorer: () => void;
  onHelp: () => void;
}) {
  return (
    <>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem" }}>
        <h1 style={{ marginTop: 0, marginBottom: "0.25rem" }}>playground</h1>
        <ShortcutHelpButton onClick={onHelp} />
      </div>
      <p style={{ marginTop: 0, color: "var(--text-muted)" }}>Pick a game to play.</p>
      <div style={{ display: "grid", gap: "0.75rem", marginTop: "1.5rem" }}>
        {GAMES.map((g) => {
          const disabled = !g.playable;
          return (
            <button
              key={g.id}
              type="button"
              className="panel-card"
              onClick={() => g.playable && onPick(g.id)}
              disabled={disabled}
              style={{
                ...CARD,
                background: disabled ? "var(--surface-subtle)" : undefined,
                cursor: disabled ? "default" : "pointer",
                color: disabled ? "#999" : undefined,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "0.75rem" }}>
                <strong style={{ fontSize: "1.1rem" }}>{g.label}</strong>
                {g.playable ? <Health h={healths[g.id]} /> : <span style={{ color: "#888" }}>UI pending</span>}
              </div>
              {g.blurb && <div style={BLURB}>{g.blurb}</div>}
            </button>
          );
        })}
      </div>
      <div style={{ display: "grid", gap: "0.75rem", marginTop: "1.5rem" }}>
        <button type="button" className="panel-card" onClick={onRecordings} style={CARD}>
          <strong style={{ fontSize: "1.1rem" }}>Recorded matches</strong>
          <div style={BLURB}>
            Replay games from an <code>eval-match</code> run, turn by turn. Served from static JSON, so no engine has
            to be running.
          </div>
        </button>
        <button type="button" className="panel-card" onClick={onTrees} style={CARD}>
          <strong style={{ fontSize: "1.1rem" }}>Minions self-play trees</strong>
          <div style={BLURB}>
            Browse the shared step-search trees saved by <code>steps-selfplay --save-trees</code>: what each game's
            move was decided on, in the analysis window's tree view.
          </div>
        </button>
        <button type="button" className="panel-card" onClick={onExplorer} style={CARD}>
          <strong style={{ fontSize: "1.1rem" }}>Minions training-data explorer</strong>
          <div style={BLURB}>
            The lattice cycle's self-play games (search, picked / anchored / played turns, tier-2 targets) and gate
            games, generation by generation, with side-by-side stats.
          </div>
        </button>
        <a
          className="panel-card"
          href={`${(import.meta.env?.VITE_MINIONS_UI_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "")}/playground`}
          target="_blank"
          rel="noopener noreferrer"
          style={{ ...CARD, textDecoration: "none", color: "inherit" }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "0.75rem" }}>
            <strong style={{ fontSize: "1.1rem" }}>Minions of Darkness UI (Playground AI) ↗</strong>
            <span className="badge badge--muted">submodule</span>
          </div>
          <div style={BLURB}>
            Play against our trained <code>minions-engine</code> lattice net directly inside the full Minions of Darkness
            web UI (7×7 &amp; 10×10), with live search candidates and 1-click deep links back to this Lattice Inspector.
            Start both together with <code>scripts/minions-ui.sh --web</code>.
          </div>
        </a>
      </div>
    </>
  );
}

// ── game view ───────────────────────────────────────────────────────────────

function GameView({
  game,
  health,
  onBack,
  onHelp,
}: {
  game: Game;
  health: EngineHealth;
  onBack: () => void;
  onHelp: () => void;
}) {
  const client = clients[game.id];
  const unifiedMinionsBar = game.id === "minions" && health.status !== "error" && !!client;
  return (
    <>
      {!unifiedMinionsBar && (
        <div className="view-header view-header--compact">
          <div className="view-header-left">
            <button type="button" className="btn btn--sm" onClick={onBack}>
              ← Menu
            </button>
            <h1 style={{ margin: 0, fontSize: "1.18rem", lineHeight: 1.2 }}>{game.label}</h1>
            <Health h={health} />
          </div>
          <div className="view-header-right">
            <ShortcutHelpButton onClick={onHelp} />
          </div>
        </div>
      )}
      {health.status === "error" || !client ? (
        <div className="error-banner" role="alert">
          <span>
            Engine not reachable at <code>{game.engineUrl}</code>. Start it with <code>{game.start}</code>.
          </span>
        </div>
      ) : game.id === "connect4" ? (
        <Connect4Board client={client} />
      ) : game.id === "amazons" ? (
        <AmazonsBoard client={client} />
      ) : game.id === "hex" ? (
        <HexBoard client={client} />
      ) : game.id === "minions" ? (
        <MinionsBoard
          client={client}
          topBar={{
            onBack,
            onHelp,
            statusBadge: <Health h={health} />,
          }}
        />
      ) : (
        <Go9Board client={client} />
      )}
    </>
  );
}

function Health({ h }: { h: EngineHealth }) {
  switch (h.status) {
    case "unknown": return <span className="badge badge--muted">checking…</span>;
    case "ok": return <span className="badge badge--ok">ok (v{h.version})</span>;
    case "error": return <span className="badge badge--danger" title={h.message}>down</span>;
  }
}

/** Real-life-inspired SVG hex-tile artwork and stat-overlay mini-icons for the
 *  6 Minions units, modeled on the physical Minions hex tokens:
 *    - 0 Necromancer: hooded robed summoner, outstretched arms with soul wisps, tall banner
 *    - 1 Zombie:      shambling undead torso, gaunt tilted head, ragged tunic, grasping hands
 *    - 2 Skeleton:    grinning bony warrior wielding a sweeping diagonal poleaxe
 *    - 3 Serpent:     coiled king cobra with flared hood and S-curved tail
 *    - 4 Warg:        fierce snarling wolf head & shaggy ruff in 3/4 profile with bared fangs
 *    - 5 Ghost:       swooping spectral wraith with glowing eyes, howling mouth & trailing wisps
 *
 *  All stat badges (cost/rebate, speed + movement type, two-hex spawn icon,
 *  attack + sword, defense + anchor/shield) are driven dynamically from `UNITS`.
 */

import type { UnitDef } from "./units";

// ── hex tile geometry ───────────────────────────────────────────────────────

/** Flat-top hexagon SVG path with softly rounded corners around (0, 0),
 *  matching the die-cut physical Minions hex tiles. */
export function roundedHexPath(radius: number, corner = 2.0): string {
  const pts: [number, number][] = Array.from({ length: 6 }, (_, k) => {
    const a = (Math.PI / 3) * k;
    return [radius * Math.cos(a), radius * Math.sin(a)];
  });
  const c = Math.min(corner, radius * 0.28);
  const segs: string[] = [];
  for (let i = 0; i < 6; i++) {
    const prev = pts[(i + 5) % 6];
    const curr = pts[i];
    const next = pts[(i + 1) % 6];
    const d1 = Math.hypot(curr[0] - prev[0], curr[1] - prev[1]) || 1;
    const d2 = Math.hypot(next[0] - curr[0], next[1] - curr[1]) || 1;
    const p1x = curr[0] - ((curr[0] - prev[0]) * c) / d1;
    const p1y = curr[1] - ((curr[1] - prev[1]) * c) / d1;
    const p2x = curr[0] + ((next[0] - curr[0]) * c) / d2;
    const p2y = curr[1] + ((next[1] - curr[1]) * c) / d2;
    segs.push(i === 0 ? `M${p1x.toFixed(2)},${p1y.toFixed(2)}` : `L${p1x.toFixed(2)},${p1y.toFixed(2)}`);
    segs.push(`Q${curr[0].toFixed(2)},${curr[1].toFixed(2)} ${p2x.toFixed(2)},${p2y.toFixed(2)}`);
  }
  segs.push("Z");
  return segs.join(" ");
}

// ── unit artwork ────────────────────────────────────────────────────────────

interface ArtPalette {
  ink: string;
  dark: string;
  mid: string;
  light: string;
  accent: string;
  eye: string;
}

const TILE_PALETTE: ArtPalette = {
  ink: "#171a21",
  dark: "#2d333f",
  mid: "#64748b",
  light: "#f3f4f6",
  accent: "#d6dbe3",
  eye: "#fef08a",
};

function monoPalette(color: string): ArtPalette {
  return {
    ink: color,
    dark: color,
    mid: color,
    light: "#151921",
    accent: color,
    eye: "#151921",
  };
}

export interface UnitGlyphProps {
  unit: number;
  /** Used in monochrome `UnitIcon` mode; ignored when `variant === "tile"`. */
  color?: string;
  /** `"tile"` renders crisp multi-tone ink-on-hex illustration like the physical pieces;
   *  `"mono"` renders a high-contrast silhouette in `color` for small UI buttons. */
  variant?: "tile" | "mono";
  scale?: number;
  x?: number;
  y?: number;
}

/** Real-life-inspired vector illustration for each unit, centered in `-13..13`. */
export function UnitGlyph({
  unit,
  color = "#e5e7eb",
  variant = "tile",
  scale = 1,
  x = 0,
  y = 0,
}: UnitGlyphProps) {
  const p = variant === "tile" ? TILE_PALETTE : monoPalette(color);
  const isTile = variant === "tile";
  const tf =
    x !== 0 || y !== 0 || scale !== 1 ? `translate(${x},${y}) scale(${scale})` : undefined;

  switch (unit) {
    case 0: // Necromancer — hooded robed figure, arms wide with soul wisps, banner behind
      return (
        <g transform={tf}>
          {/* Tall vertical banner rising behind hood */}
          <line x1={0} y1={-12.8} x2={0} y2={-4.5} stroke={p.ink} strokeWidth={1.1} strokeLinecap="round" />
          <path
            d="M-3.1,-12.2 L3.1,-12.2 L3.1,-6.4 L0,-7.5 L-3.1,-6.4 Z"
            fill={isTile ? p.light : p.ink}
            stroke={p.ink}
            strokeWidth={0.85}
            strokeLinejoin="round"
          />
          <path
            d="M-1.35,-10.9 L1.35,-8.3 M1.35,-10.9 L-1.35,-8.3"
            stroke={isTile ? p.ink : p.light}
            strokeWidth={0.95}
            strokeLinecap="round"
          />
          {/* Outstretched wide-sleeved robe arms */}
          <path
            d="M-2.8,-2.8 L-9.4,-3.8 L-9.8,-1.3 L-4.8,2.2 L-3.4,1.2 Z"
            fill={p.dark}
            stroke={p.ink}
            strokeWidth={0.8}
            strokeLinejoin="round"
          />
          <path
            d="M2.8,-2.8 L9.4,-3.8 L9.8,-1.3 L4.8,2.2 L3.4,1.2 Z"
            fill={p.dark}
            stroke={p.ink}
            strokeWidth={0.8}
            strokeLinejoin="round"
          />
          {/* Robe body */}
          <path
            d="M-3.6,-2.8 L3.6,-2.8 L6.2,9.8 L-6.2,9.8 Z"
            fill={p.dark}
            stroke={p.ink}
            strokeWidth={0.85}
            strokeLinejoin="round"
          />
          {/* Pale ivory robe front trim / shawl */}
          <path
            d="M-2.2,-2.6 L0,3.2 L2.2,-2.6 L3.2,8.8 L1.3,8.8 L0,4.8 L-1.3,8.8 L-3.2,8.8 Z"
            fill={isTile ? p.light : p.light}
            opacity={isTile ? 0.92 : 0.78}
          />
          {/* Pointed hood & shadowed face */}
          <path
            d="M0,-7.6 C2.7,-7.4 4.1,-5.1 3.7,-2.2 L-3.7,-2.2 C-4.1,-5.1 -2.7,-7.4 0,-7.6 Z"
            fill={p.ink}
            stroke={isTile ? p.light : p.ink}
            strokeWidth={isTile ? 0.55 : 0.6}
          />
          <ellipse cx={0} cy={-4.4} rx={2.0} ry={2.1} fill={isTile ? "#0d1016" : p.light} />
          {isTile && (
            <>
              <circle cx={-0.85} cy={-4.4} r={0.55} fill={p.eye} />
              <circle cx={0.85} cy={-4.4} r={0.55} fill={p.eye} />
            </>
          )}
          {/* Swirling soul wisps in both hands */}
          <g fill="none" stroke={isTile ? p.light : p.ink} strokeWidth={1.05} strokeLinecap="round">
            <circle cx={-10.3} cy={-2.8} r={2.0} fill={isTile ? "rgba(243,244,246,0.35)" : "none"} />
            <path d="M-11.6,-4.4 C-10.2,-5.6 -8.4,-4.4 -9.4,-2.4" stroke={p.ink} strokeWidth={0.7} />
            <circle cx={10.3} cy={-2.8} r={2.0} fill={isTile ? "rgba(243,244,246,0.35)" : "none"} />
            <path d="M11.6,-4.4 C10.2,-5.6 8.4,-4.4 9.4,-2.4" stroke={p.ink} strokeWidth={0.7} />
          </g>
        </g>
      );

    case 1: // Zombie — shambling undead leaning forward, outstretched clawed hands, ragged shirt
      return (
        <g transform={tf}>
          {/* Left raised reaching arm + clawed hand */}
          <path
            d="M-2.5,-2.6 L-7.4,-5.4 L-10.4,-4.2 L-8.6,-6.8 L-11.2,-6.5 L-8.2,-8.2 L-6.2,-6.8 L-1.6,-4.5 Z"
            fill={isTile ? p.accent : p.ink}
            stroke={p.ink}
            strokeWidth={0.8}
            strokeLinejoin="round"
          />
          {/* Right reaching lower arm + grasping fingers */}
          <path
            d="M3.2,0.5 L7.6,2.8 L10.6,2.2 L8.8,4.4 L10.8,5.2 L7.8,5.5 L6.4,4.2 L2.0,2.8 Z"
            fill={isTile ? p.accent : p.ink}
            stroke={p.ink}
            strokeWidth={0.8}
            strokeLinejoin="round"
          />
          {/* Tattered dark torso / ragged tunic */}
          <path
            d="M-4.2,-4.0 L3.0,-3.2 L4.4,5.4 L2.6,3.8 L1.0,6.6 L-0.8,4.6 L-2.6,7.0 L-3.8,4.4 L-5.6,5.8 Z"
            fill={p.dark}
            stroke={p.ink}
            strokeWidth={0.85}
            strokeLinejoin="round"
          />
          {/* Exposed pale shoulder / rib tear */}
          {isTile && (
            <path d="M-2.8,-2.8 L0.2,-2.2 L-0.8,-0.2 L-3.2,-0.8 Z" fill={p.accent} opacity={0.85} />
          )}
          {/* Shambling lower torso / legs stub */}
          <path
            d="M-3.4,5.2 L-4.4,9.8 L-1.2,9.8 L-0.4,6.4 L1.0,9.8 L4.0,9.8 L2.8,5.0 Z"
            fill={isTile ? p.mid : p.ink}
            stroke={p.ink}
            strokeWidth={0.8}
            strokeLinejoin="round"
          />
          {/* Gaunt tilted undead head */}
          <g transform="translate(2.5,-5.8) rotate(16)">
            <ellipse cx={0} cy={0} rx={3.1} ry={3.5} fill={isTile ? p.light : p.ink} stroke={p.ink} strokeWidth={0.85} />
            {/* Sunken eyes & gaping mouth */}
            <circle cx={-1.1} cy={-0.6} r={0.78} fill={isTile ? p.ink : p.light} />
            <circle cx={1.1} cy={-0.5} r={0.78} fill={isTile ? p.ink : p.light} />
            <ellipse cx={0.1} cy={1.6} rx={1.15} ry={0.85} fill={isTile ? p.ink : p.light} />
          </g>
        </g>
      );

    case 2: // Skeleton — bony skull/ribcage warrior wielding huge diagonal poleaxe/halberd
      return (
        <g transform={tf}>
          {/* Huge diagonal halberd shaft */}
          <line
            x1={-8.4}
            y1={-9.2}
            x2={6.8}
            y2={9.4}
            stroke={p.ink}
            strokeWidth={1.65}
            strokeLinecap="round"
          />
          {/* Top spear spike */}
          <path
            d="M-8.4,-9.2 L-10.8,-11.8 L-6.8,-10.2 Z"
            fill={isTile ? p.light : p.ink}
            stroke={p.ink}
            strokeWidth={0.75}
            strokeLinejoin="round"
          />
          {/* Sweeping crescent battle-axe blade */}
          <path
            d="M-7.2,-7.6 C-12.2,-4.4 -11.6,1.8 -5.4,3.8 C-6.4,0.4 -6.0,-3.2 -3.4,-5.4 Z"
            fill={isTile ? p.light : p.ink}
            stroke={p.ink}
            strokeWidth={0.9}
            strokeLinejoin="round"
          />
          {isTile && (
            <path
              d="M-9.8,-2.8 C-9.6,0.2 -8.2,2.0 -6.4,2.8"
              fill="none"
              stroke={p.mid}
              strokeWidth={0.85}
              strokeLinecap="round"
            />
          )}
          {/* Back halberd fluke */}
          <path d="M-5.2,-6.0 L-2.6,-8.0 L-3.8,-4.5 Z" fill={p.dark} stroke={p.ink} strokeWidth={0.7} />

          {/* Skeleton spine & ribcage on right-center */}
          <line x1={3.4} y1={-3.0} x2={3.0} y2={6.2} stroke={p.ink} strokeWidth={1.6} strokeLinecap="round" />
          <g fill="none" stroke={isTile ? p.light : p.ink} strokeWidth={1.15} strokeLinecap="round">
            <path d="M0.6,-1.6 C2.2,-2.2 4.8,-2.0 6.2,-1.2" />
            <path d="M0.8,0.2 C2.4,-0.3 4.8,-0.1 6.0,0.6" />
            <path d="M1.2,2.0 C2.6,1.6 4.6,1.8 5.6,2.4" />
          </g>
          {/* Rib outline contrast on tile */}
          {isTile && (
            <g fill="none" stroke={p.ink} strokeWidth={0.45} strokeLinecap="round">
              <path d="M0.6,-1.6 C2.2,-2.2 4.8,-2.0 6.2,-1.2" />
              <path d="M0.8,0.2 C2.4,-0.3 4.8,-0.1 6.0,0.6" />
              <path d="M1.2,2.0 C2.6,1.6 4.6,1.8 5.6,2.4" />
            </g>
          )}
          {/* Pelvis & legs */}
          <path
            d="M1.0,4.8 L5.2,5.0 L4.6,6.8 L1.4,6.6 Z"
            fill={isTile ? p.light : p.ink}
            stroke={p.ink}
            strokeWidth={0.75}
          />
          <path
            d="M1.8,6.8 L0.8,10.0 M4.4,6.8 L5.6,10.0"
            stroke={isTile ? p.light : p.ink}
            strokeWidth={1.45}
            strokeLinecap="round"
          />
          {/* Bony arms gripping the poleaxe shaft */}
          <path
            d="M0.8,-1.8 L-2.8,-1.2 L-1.2,0.2 M5.6,-0.8 L3.2,2.8 L0.8,2.2"
            fill="none"
            stroke={isTile ? p.light : p.ink}
            strokeWidth={1.3}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          {/* Grinning skull */}
          <g transform="translate(3.4,-6.2)">
            <path
              d="M0,-3.2 C2.2,-3.2 3.2,-1.7 3.0,0.3 C2.8,1.5 2.0,2.2 1.6,2.8 L-1.6,2.8 C-2.0,2.2 -2.8,1.5 -3.0,0.3 C-3.2,-1.7 -2.2,-3.2 0,-3.2 Z"
              fill={isTile ? p.light : p.ink}
              stroke={p.ink}
              strokeWidth={0.85}
            />
            <circle cx={-1.15} cy={-0.4} r={0.85} fill={isTile ? p.ink : p.light} />
            <circle cx={1.15} cy={-0.4} r={0.85} fill={isTile ? p.ink : p.light} />
            <path d="M-0.4,1.0 L0,0.4 L0.4,1.0 Z" fill={isTile ? p.ink : p.light} />
            <path
              d="M-1.2,2.1 L1.2,2.1 M-0.6,1.7 L-0.6,2.6 M0.6,1.7 L0.6,2.6"
              stroke={isTile ? p.ink : p.light}
              strokeWidth={0.55}
            />
          </g>
        </g>
      );

    case 3: // Serpent — coiled King Cobra with broad flared hood and S-curved tail
      return (
        <g transform={tf}>
          {/* Sinuous S-curved coiled tail sweeping left & down */}
          <path
            d="M2.0,2.6 C-1.8,2.2 -3.4,-1.8 -7.2,-1.4 C-10.8,-1.0 -11.4,3.4 -8.2,5.6 C-5.4,7.4 -1.4,6.4 0.8,8.4 C2.6,10.0 -1.8,10.6 -5.2,9.2"
            fill="none"
            stroke={p.ink}
            strokeWidth={3.3}
            strokeLinecap="round"
          />
          <path
            d="M2.0,2.6 C-1.8,2.2 -3.4,-1.8 -7.2,-1.4 C-10.8,-1.0 -11.4,3.4 -8.2,5.6 C-5.4,7.4 -1.4,6.4 0.8,8.4 C2.6,10.0 -1.8,10.6 -5.2,9.2"
            fill="none"
            stroke={isTile ? p.mid : p.ink}
            strokeWidth={1.8}
            strokeLinecap="round"
          />
          {/* Broad flared King Cobra hood rising right-center */}
          <path
            d="M3.2,8.8 C0.2,6.2 -0.6,1.8 0.4,-2.4 C1.2,-5.8 3.6,-8.6 6.4,-8.2 C9.6,-7.8 11.2,-4.0 10.2,0.4 C9.4,4.2 7.2,7.2 4.6,9.2 Z"
            fill={isTile ? p.dark : p.ink}
            stroke={p.ink}
            strokeWidth={0.9}
            strokeLinejoin="round"
          />
          {/* Pale ribbed cobra belly / inner hood markings */}
          <path
            d="M4.2,7.4 C2.4,4.4 2.2,0.4 3.4,-3.4 C4.2,-5.8 5.8,-6.8 6.8,-6.2 C8.2,-5.2 8.2,-1.8 7.4,1.6 C6.6,4.8 5.4,6.6 4.2,7.4 Z"
            fill={isTile ? p.accent : p.light}
            opacity={isTile ? 0.92 : 0.7}
          />
          {isTile && (
            <g stroke={p.dark} strokeWidth={0.65} strokeLinecap="round" opacity={0.8}>
              <path d="M3.4,-2.4 L7.4,-2.0" />
              <path d="M3.0,-0.2 L7.4,0.2" />
              <path d="M3.0,2.0 L7.0,2.4" />
              <path d="M3.4,4.2 L6.2,4.4" />
            </g>
          )}
          {/* Raised cobra head facing left */}
          <path
            d="M6.4,-8.2 C4.6,-9.4 1.6,-9.2 -0.4,-7.4 C-1.4,-6.4 -1.0,-4.8 0.6,-4.4 L4.6,-4.8 Z"
            fill={isTile ? p.dark : p.ink}
            stroke={p.ink}
            strokeWidth={0.85}
            strokeLinejoin="round"
          />
          {/* Eye & tiny forked tongue */}
          <circle cx={1.7} cy={-6.8} r={0.85} fill={isTile ? p.eye : p.light} />
          <path
            d="M-0.9,-5.6 L-3.2,-5.0 M-2.4,-5.2 L-3.5,-6.2 M-2.4,-5.2 L-3.5,-4.0"
            fill="none"
            stroke={isTile ? "#dc2626" : p.ink}
            strokeWidth={0.7}
            strokeLinecap="round"
          />
        </g>
      );

    case 4: // Warg — fierce snarling dire-wolf head & shaggy neck ruff in 3/4 profile
      return (
        <g transform={tf}>
          {/* Shaggy neck ruff & wolf head silhouette */}
          <path
            d="M-9.6,8.6 L-10.2,3.4 L-7.6,-2.2 L-5.2,-4.4 L-4.8,-10.8 L-0.4,-6.4 L1.4,-6.2 L3.4,-10.2 L4.4,-5.2 L7.2,-3.2 L11.0,-1.4 L10.6,1.2 L5.8,1.2 L9.6,3.4 L7.6,5.4 L3.4,4.4 L0.8,6.6 L-1.6,5.8 L-2.6,8.8 L-5.4,7.4 L-7.2,9.2 Z"
            fill={isTile ? p.accent : p.ink}
            stroke={p.ink}
            strokeWidth={0.95}
            strokeLinejoin="round"
          />
          {/* Inner ear shadows */}
          <path d="M-4.0,-9.2 L-1.8,-6.2 L-4.2,-5.4 Z" fill={isTile ? p.dark : p.light} />
          <path d="M3.1,-8.8 L3.8,-5.4 L2.2,-5.8 Z" fill={isTile ? p.dark : p.light} />
          {/* Dark fur shading along neck & brow */}
          {isTile && (
            <path
              d="M-8.8,6.8 L-6.4,-0.8 L-2.8,-3.6 L2.4,-3.8 L5.2,-2.2 L1.6,-1.6 L-2.2,1.2 L-4.4,6.4 Z"
              fill={p.mid}
              opacity={0.48}
            />
          )}
          {/* Snarling dark open mouth & black nose */}
          <path
            d="M4.0,0.4 L10.2,0.8 L8.4,3.8 L3.6,2.8 Z"
            fill={isTile ? p.ink : p.light}
          />
          <circle cx={10.4} cy={-0.6} r={1.15} fill={p.ink} />
          {/* Sharp bared white fangs */}
          <path
            d="M5.4,0.6 L6.0,2.2 L6.6,0.7 M7.6,0.7 L8.2,2.5 L8.9,0.8 M6.6,3.2 L7.2,1.9 L7.7,3.3"
            fill={isTile ? p.light : p.ink}
            stroke={p.ink}
            strokeWidth={0.35}
          />
          {/* Fierce slanted wolf eye */}
          <path
            d="M0.4,-3.2 L3.4,-2.4 L2.2,-1.2 L0.4,-1.8 Z"
            fill={isTile ? p.ink : p.light}
          />
          {isTile && <circle cx={2.0} cy={-2.2} r={0.55} fill={p.eye} />}
        </g>
      );

    case 5: // Ghost — swooping spectral wraith with menacing hood, glowing eyes & trailing wisps
      return (
        <g transform={tf}>
          {/* Swooping spectral wraith cloak & ragged trailing ectoplasm */}
          <path
            d="M4.2,-9.6 C7.4,-9.2 8.8,-6.2 7.8,-3.2 L11.4,-1.4 L7.6,1.0 C6.2,4.2 3.8,6.6 -0.2,8.0 L2.2,9.8 L-2.6,8.4 L-6.2,10.2 L-5.2,6.8 L-10.8,8.2 L-7.2,3.4 L-11.2,2.2 L-6.4,-1.4 C-4.2,-3.2 -2.0,-4.4 -0.4,-5.4 C0.0,-8.0 1.6,-9.8 4.2,-9.6 Z"
            fill={isTile ? p.light : p.ink}
            fillOpacity={isTile ? 0.92 : 1}
            stroke={p.ink}
            strokeWidth={0.95}
            strokeLinejoin="round"
          />
          {/* Outstretched spectral front claw */}
          <path
            d="M5.6,-2.4 L10.8,-3.4 L9.2,-1.6 L11.6,-0.8 L8.4,0.6"
            fill="none"
            stroke={p.ink}
            strokeWidth={0.85}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          {/* Inner shroud contour folds for wraith depth */}
          {isTile && (
            <path
              d="M5.4,-0.4 C2.8,2.2 -1.0,4.2 -6.2,6.0 M1.8,-1.8 C-1.2,0.4 -4.0,1.8 -7.8,2.6"
              fill="none"
              stroke={p.mid}
              strokeWidth={0.9}
              strokeLinecap="round"
              opacity={0.75}
            />
          )}
          {/* Shadowed spectral hood hollow + fierce glowing eyes & wailing mouth */}
          <ellipse cx={3.8} cy={-5.0} rx={2.8} ry={3.0} fill={isTile ? p.dark : p.light} opacity={isTile ? 0.88 : 0.85} />
          <path d="M1.6,-6.2 L3.4,-5.2 L1.8,-4.6 Z" fill={isTile ? p.eye : p.ink} />
          <path d="M6.0,-6.2 L4.2,-5.2 L5.8,-4.6 Z" fill={isTile ? p.eye : p.ink} />
          <path d="M3.0,-3.8 C3.4,-2.4 4.2,-2.4 4.6,-3.8 Z" fill={isTile ? p.light : p.ink} />
        </g>
      );

    default:
      return null;
  }
}

// ── Physical-Tile Stat Overlay Mini-Icons ───────────────────────────────────

const STAT_INK = "#111827";
const STAT_RIBBON_FILL = "rgba(255,255,255,0.92)";
const STAT_RIBBON_STROKE = "rgba(17,24,39,0.22)";

/** Tiny staggered pair of footprints (normal movement). */
function FootprintsIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} fill={STAT_INK}>
      {/* Left foot (higher) */}
      <ellipse cx={-1.05} cy={-1.0} rx={0.75} ry={1.25} transform="rotate(-12 -1.05 -1.0)" />
      <circle cx={-0.7} cy={0.75} r={0.55} />
      {/* Right foot (lower) */}
      <ellipse cx={1.05} cy={-0.1} rx={0.75} ry={1.25} transform="rotate(10 1.05 -0.1)" />
      <circle cx={0.85} cy={1.65} r={0.55} />
    </g>
  );
}

/** Tiny pair of spread upward wings (flying movement). */
function WingsIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} fill={STAT_INK}>
      <path d="M-0.5,1.4 C-2.2,0.8 -2.8,-1.0 -1.6,-2.3 C-1.6,-1.1 -1.1,-0.2 -0.4,0.2 Z" />
      <path d="M0.5,1.4 C2.2,0.8 2.8,-1.0 1.6,-2.3 C1.6,-1.1 1.1,-0.2 0.4,0.2 Z" />
      <path d="M-0.4,1.9 C-1.5,1.6 -2.1,0.5 -1.8,-0.5 C-1.4,0.3 -0.9,0.8 -0.3,1.1 Z" />
      <path d="M0.4,1.9 C1.5,1.6 2.1,0.5 1.8,-0.5 C1.4,0.3 0.9,0.8 0.3,1.1 Z" />
    </g>
  );
}

/** Tiny shambling/lumbering walker silhouette (lumbering movement). */
function LumberingIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} fill={STAT_INK} stroke={STAT_INK} strokeLinecap="round">
      <circle cx={0.35} cy={-1.75} r={0.65} stroke="none" />
      <path d="M0.2,-1.0 L-0.3,0.4 L-1.2,2.0 M-0.3,0.4 L1.1,2.0 M0.1,-0.5 L1.4,0.3 M0.1,-0.5 L-1.1,0.2" fill="none" strokeWidth={0.75} />
    </g>
  );
}

/** Two-hex spawn badge (shaded hex -> curved arrow -> adjacent white hex). */
function SpawnHexIcon({ x, y }: { x: number; y: number }) {
  // Two tiny pointy-top hexes side by side with a curved arrow from left to right
  const hex = (cx: number, cy: number, r: number) =>
    Array.from({ length: 6 }, (_, k) => {
      const a = (Math.PI / 3) * k - Math.PI / 6;
      return `${(cx + r * Math.cos(a)).toFixed(2)},${(cy + r * Math.sin(a)).toFixed(2)}`;
    }).join(" ");
  return (
    <g transform={`translate(${x},${y})`}>
      <polygon points={hex(-2.0, -0.35, 1.9)} fill="#cbd5e1" stroke={STAT_INK} strokeWidth={0.55} />
      <polygon points={hex(2.0, -0.35, 1.9)} fill="#ffffff" stroke={STAT_INK} strokeWidth={0.55} />
      <path
        d="M-1.9,1.0 C-0.8,2.5 1.1,2.4 1.9,0.6"
        fill="none"
        stroke={STAT_INK}
        strokeWidth={0.85}
        strokeLinecap="round"
      />
      <path d="M1.1,0.7 L2.1,0.1 L2.4,1.2 Z" fill={STAT_INK} />
    </g>
  );
}

/** Diagonal sword icon (attack). */
function SwordIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} stroke={STAT_INK} fill={STAT_INK} strokeLinecap="round">
      {/* Blade + hilt */}
      <path d="M-1.7,-1.9 L1.6,1.5" strokeWidth={1.15} />
      <path d="M-2.1,-2.2 L-1.1,-2.0 L-1.9,-1.2 Z" stroke="none" />
      {/* Crossguard */}
      <path d="M-0.2,1.6 L1.6,-0.2" strokeWidth={0.85} />
      {/* Pommel */}
      <circle cx={1.85} cy={1.8} r={0.5} stroke="none" />
    </g>
  );
}

/** Anchor icon (persistent defense — keeps damage across turns). */
function AnchorIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} fill="none" stroke={STAT_INK} strokeLinecap="round" strokeLinejoin="round">
      <circle cx={0} cy={-1.65} r={0.55} strokeWidth={0.65} />
      <line x1={0} y1={-1.05} x2={0} y2={1.9} strokeWidth={0.75} />
      <line x1={-1.1} y1={-0.35} x2={1.1} y2={-0.35} strokeWidth={0.65} />
      <path d="M-1.75,0.55 C-1.6,1.85 1.6,1.85 1.75,0.55" strokeWidth={0.75} />
      <path d="M-2.0,0.85 L-1.75,0.35 L-1.2,0.7" strokeWidth={0.55} />
      <path d="M2.0,0.85 L1.75,0.35 L1.2,0.7" strokeWidth={0.55} />
    </g>
  );
}

/** Solid heater shield icon (non-persistent defense). */
function ShieldIcon({ x, y }: { x: number; y: number }) {
  return (
    <path
      transform={`translate(${x},${y})`}
      d="M-1.65,-1.85 L1.65,-1.85 L1.65,-0.1 C1.65,1.15 0.7,1.9 0,2.2 C-0.7,1.9 -1.65,1.15 -1.65,-0.1 Z"
      fill={STAT_INK}
    />
  );
}

// ── Full Real-Life Hex Stat Overlay ─────────────────────────────────────────

export interface HexStatsOverlayProps {
  def: UnitDef;
  dmg: number;
  hp: number;
  /** Hex tile radius (`r - 2.6`, ~18.4 at default `HEX_R = 21`). */
  tileR: number;
}

/** Physical-token-style stat overlay laid onto the edges of a flat-top hex tile:
 *  - Top strip (buyable units): `$cost/rebate`
 *  - Mid-left strip: `speed` + movement type icon (footprints / wings / walker)
 *  - Mid-right badge (`def.spawn`): two-hex spawn icon
 *  - Bottom strip: `atk` + sword, `def` (or remaining HP in red if damaged) + anchor/shield */
export function HexStatsOverlay({ def, dmg, hp, tileR }: HexStatsOverlayProps) {
  const s = tileR / 18.4;
  const atkStr = def.attack === "unsummon" ? "*" : String(def.damage);
  const defVal = dmg > 0 ? hp : def.defense;
  const bothMoveIcons = !!def.flying && !!def.lumbering;
  const speedW = bothMoveIcons ? 13.8 : 10.6;

  return (
    <g transform={s !== 1 ? `scale(${s})` : undefined}>
      {/* Top ribbon: $cost/rebate (buyable units only, matching physical pieces) */}
      {def.cost > 0 && (
        <g>
          <rect
            x={-8.4}
            y={-15.4}
            width={16.8}
            height={5.4}
            rx={1.4}
            fill={STAT_RIBBON_FILL}
            stroke={STAT_RIBBON_STROKE}
            strokeWidth={0.45}
          />
          <text
            x={0}
            y={-12.6}
            textAnchor="middle"
            dy="0.35em"
            fontSize={4.8}
            fontWeight={800}
            fill={STAT_INK}
            style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif" }}
          >
            ${def.cost}/{def.rebate}
          </text>
        </g>
      )}

      {/* Mid-left ribbon: speed + movement-type icon */}
      <g>
        <rect
          x={-15.4}
          y={0.4}
          width={speedW}
          height={5.8}
          rx={1.3}
          fill={STAT_RIBBON_FILL}
          stroke={STAT_RIBBON_STROKE}
          strokeWidth={0.4}
        />
        <text
          x={-14.0}
          y={3.4}
          textAnchor="start"
          dy="0.35em"
          fontSize={5.2}
          fontWeight={900}
          fill={STAT_INK}
          style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif" }}
        >
          {def.speed}
        </text>
        {bothMoveIcons ? (
          <>
            <WingsIcon x={-8.2} y={3.3} />
            <LumberingIcon x={-4.0} y={3.3} />
          </>
        ) : def.flying ? (
          <WingsIcon x={-7.6} y={3.3} />
        ) : def.lumbering ? (
          <LumberingIcon x={-7.6} y={3.3} />
        ) : (
          <FootprintsIcon x={-7.6} y={3.2} />
        )}
      </g>

      {/* Mid-right badge: two-hex spawn icon (Necromancer & Zombie) */}
      {def.spawn && (
        <g>
          <rect
            x={5.8}
            y={0.4}
            width={9.6}
            height={5.8}
            rx={1.3}
            fill={STAT_RIBBON_FILL}
            stroke={STAT_RIBBON_STROKE}
            strokeWidth={0.4}
          />
          <SpawnHexIcon x={10.6} y={3.3} />
        </g>
      )}

      {/* Bottom ribbon: attack + sword | defense + anchor (persistent) / shield */}
      <g>
        <rect
          x={-9.2}
          y={9.5}
          width={18.4}
          height={5.8}
          rx={1.3}
          fill={STAT_RIBBON_FILL}
          stroke={STAT_RIBBON_STROKE}
          strokeWidth={0.4}
        />
        {/* Attack number + sword */}
        <text
          x={-6.2}
          y={12.5}
          textAnchor="middle"
          dy="0.35em"
          fontSize={5.2}
          fontWeight={900}
          fill={STAT_INK}
          style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif" }}
        >
          {atkStr}
        </text>
        <SwordIcon x={-2.5} y={12.4} />
        {/* Defense number (red if damaged) + anchor or shield */}
        <text
          x={2.7}
          y={12.5}
          textAnchor="middle"
          dy="0.35em"
          fontSize={5.2}
          fontWeight={900}
          fill={dmg > 0 ? "#dc2626" : STAT_INK}
          style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif" }}
        >
          {defVal}
        </text>
        {def.persistent ? <AnchorIcon x={6.4} y={12.4} /> : <ShieldIcon x={6.4} y={12.4} />}
      </g>
    </g>
  );
}

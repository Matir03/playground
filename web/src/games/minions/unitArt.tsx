/** Minimal, iconic single-color SVG silhouettes and physical-token-style hex
 *  stat overlays for the 6 Minions units:
 *    - 0 Necromancer: hooded robed summoner with outstretched sleeves & twin summoning orbs
 *    - 1 Zombie:      hunched shambling figure in profile reaching forward, tattered hem
 *    - 2 Skeleton:    crisp skull paired with a sweeping diagonal executioner's poleaxe
 *    - 3 Serpent:     coiled king cobra with flared hood and graceful S-curved tail
 *    - 4 Warg:        sleek heraldic snarling wolf head in profile
 *    - 5 Ghost:       aerodynamic swooping wraith with haunting slanted eyes & wispy trails
 *
 *  All stat bands (cost/rebate, speed + movement type, two-hex spawn badge,
 *  attack + sword, defense + anchor/shield) are driven dynamically from `UNITS`.
 */

import { FALLBACK_UNIT_CHARS, formatUnitAttack, type UnitDef } from "./units";

// ── hex tile geometry ───────────────────────────────────────────────────────

/** Flat-top hexagon SVG path with softly rounded corners around (0, 0),
 *  matching the die-cut physical Minions hex tiles. */
export function roundedHexPath(radius: number, corner = 1.8): string {
  const pts: [number, number][] = Array.from({ length: 6 }, (_, k) => {
    const a = (Math.PI / 3) * k;
    return [radius * Math.cos(a), radius * Math.sin(a)];
  });
  const c = Math.min(corner, radius * 0.25);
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

// ── unit silhouettes ────────────────────────────────────────────────────────

export interface UnitGlyphProps {
  unit: number;
  /** Optional unit definition for variable roster slots (`unit >= 6`) or specialized necromancers. */
  def?: UnitDef | null;
  /** Primary flat silhouette fill color. */
  color: string;
  /** Cutout fill color for crisp negative-space details (tile fill on board, dark surface in UI). */
  cutout?: string;
  scale?: number;
  x?: number;
  y?: number;
}

/** Clean, minimal monochrome vector glyph for each unit, centered in `-12..12`. */
export function UnitGlyph({
  unit,
  def,
  color,
  cutout = "#181c24",
  scale = 1,
  x = 0,
  y = 0,
}: UnitGlyphProps) {
  const tf =
    x !== 0 || y !== 0 || scale !== 1 ? `translate(${x},${y}) scale(${scale})` : undefined;

  switch (unit) {
    case 0: // Necromancer — clean icon-like asymmetric-arm N5 silhouette + full-pole blank banner clear of head
      return (
        <g transform={tf} fill={color}>
          {/* Full-height banner pole extending to the floor behind left sleeve, banner fully clear of hood */}
          <line x1={-6.4} y1={-12.4} x2={-6.4} y2={9.8} stroke={color} strokeWidth={1.3} strokeLinecap="round" />
          <line x1={-9.2} y1={-11.8} x2={-3.6} y2={-11.8} stroke={color} strokeWidth={1.3} strokeLinecap="round" />
          <rect x={-8.6} y={-11.6} width={4.4} height={6.4} rx={0.45} fill={cutout} stroke={color} strokeWidth={1.15} />
          {/* Smooth rounded faceless hood + A5 asymmetric sleeves (left raised, right sweeping low) + flared robe */}
          <g transform="translate(1.2,0)">
            <path d="M0,-8.6 C2.6,-8.6 4.0,-6.6 3.8,-3.6 C7.0,-3.2 9.6,-1.8 11.4,0.8 C10.6,3.4 9.2,5.2 7.2,6.0 C6.2,4.0 5.2,2.4 4.0,1.8 L6.2,9.8 L-6.2,9.8 L-4.0,1.6 C-5.2,1.8 -6.4,2.4 -7.6,3.2 C-9.4,1.4 -10.8,-1.0 -11.4,-4.0 C-9.2,-4.4 -6.6,-4.2 -3.8,-3.6 C-4.0,-6.6 -2.6,-8.6 0,-8.6 Z" />
            {/* Smooth rounded faceless oval void (no eyes) */}
            <ellipse cx={0} cy={-5.0} rx={1.9} ry={2.25} fill={cutout} />
            {/* Crisp tapered vertical robe slit */}
            <path d="M-1.1,-1.5 L1.1,-1.5 L0.55,6.8 L0,8.8 L-0.55,6.8 Z" fill={cutout} />
          </g>
        </g>
      );

    case 1: // Zombie — bold front-3/4 shambling undead (matching physical tile's lurching pose in clean flat silhouette)
      return (
        <g transform={tf} fill={color}>
          {/* Tilted gaunt head */}
          <ellipse cx={0.8} cy={-6.8} rx={2.8} ry={3.0} transform="rotate(14 0.8 -6.8)" />
          <circle cx={-0.3} cy={-7.1} r={0.68} fill={cutout} />
          <circle cx={1.8} cy={-6.6} r={0.68} fill={cutout} />
          {/* Uneven lurching shoulders, outstretched arms (left high, right low) & ragged torn torso */}
          <path d="M-2.4,-4.0 L-6.8,-6.0 L-9.6,-5.0 L-8.0,-3.4 L-9.4,-2.4 L-6.6,-3.2 L-3.6,-1.6 L-4.8,8.4 L-2.4,6.4 L-0.4,8.8 L1.4,6.4 L3.4,8.6 L4.0,0.4 L7.4,2.0 L9.8,1.2 L8.4,0.0 L9.6,-1.0 L7.0,-0.4 L3.4,-2.6 C2.0,-3.6 -0.6,-4.2 -2.4,-4.0 Z" />
        </g>
      );

    case 2: // Skeleton — skeletal warrior unit wielding a sweeping diagonal poleaxe
      return (
        <g transform={tf} fill={color}>
          {/* Diagonal halberd shaft + spear tip */}
          <path d="M-9.8,-10.0 L-6.4,-8.0 L4.4,8.8 L3.2,9.6 L-7.6,-7.2 Z" />
          {/* Broad sweeping crescent battle-axe blade */}
          <path d="M-7.2,-6.8 C-11.2,-3.8 -10.8,1.8 -5.0,3.6 C-6.2,0.6 -5.8,-2.4 -3.4,-4.6 Z" />
          {/* Back halberd fluke */}
          <path d="M-4.8,-5.8 L-2.4,-7.6 L-3.6,-4.6 Z" />
          {/* Skeletal warrior figure: skull, ribcage torso, gripping arms & striding legs */}
          <path d="M3.4,-9.4 C5.4,-9.4 6.6,-7.9 6.4,-6.0 C6.2,-4.9 5.5,-4.2 5.0,-3.8 L6.8,-2.8 L7.4,1.0 L4.6,2.8 L6.2,8.8 L4.0,8.8 L2.6,4.2 L0.8,8.8 L-1.2,8.8 L0.8,2.6 L0.2,-2.6 L-3.4,-1.4 L-3.8,-2.8 L1.4,-4.0 C0.8,-4.5 0.4,-5.2 0.4,-6.2 C0.4,-8.0 1.6,-9.4 3.4,-9.4 Z" />
          {/* Lower arm reaching forward across to grip the shaft */}
          <path d="M5.6,-1.6 L1.4,1.6 L-0.4,0.8 L3.8,-2.6 Z" />
          {/* Skull eye hollows + 3 crisp ribcage cutout slits */}
          <circle cx={2.2} cy={-6.8} r={0.8} fill={cutout} />
          <circle cx={4.6} cy={-6.8} r={0.8} fill={cutout} />
          <path
            d="M1.6,-2.4 L5.0,-2.0 M1.6,-0.8 L4.8,-0.4 M1.8,0.8 L4.4,1.2"
            stroke={cutout}
            strokeWidth={0.8}
            strokeLinecap="round"
          />
        </g>
      );

    case 3: // Serpent — sleek heraldic coiled King Cobra with flared hood
      return (
        <g transform={tf} fill={color}>
          {/* Raised head, broad flared hood & flowing S-coil body */}
          <path d="M2.6,-9.4 C0.4,-9.4 -1.8,-8.4 -3.2,-6.8 C-1.8,-5.4 0.0,-5.3 1.5,-5.8 C0.0,-3.8 -0.4,-0.8 0.6,1.8 C-1.6,1.0 -3.6,-1.6 -6.8,-1.2 C-10.0,-0.8 -10.6,3.2 -7.8,5.4 C-5.4,7.2 -1.6,6.8 1.2,7.8 C3.6,8.6 6.4,8.0 7.6,6.2 C5.4,6.4 3.6,5.8 2.4,4.8 C5.6,4.2 8.2,1.6 8.8,-2.0 C9.4,-5.8 6.8,-9.4 2.6,-9.4 Z" />
          {/* Tapered tail flourish underneath */}
          <path d="M-8.6,4.4 C-6.4,8.2 -1.6,9.4 4.2,8.8 C0.2,8.2 -3.4,7.4 -5.6,5.8 Z" />
          {/* Clean cobra eye + twin stylized hood arcs */}
          <ellipse cx={0.1} cy={-7.4} rx={0.95} ry={0.65} transform="rotate(-12 0.1 -7.4)" fill={cutout} />
          <path
            d="M4.2,-5.8 C6.4,-4.4 6.6,-1.2 4.6,1.4 M2.8,-4.2 C4.2,-3.0 4.2,-0.6 2.8,1.2"
            fill="none"
            stroke={cutout}
            strokeWidth={0.95}
            strokeLinecap="round"
          />
        </g>
      );

    case 4: // Warg — clean bold geometric wolf head profile (close to original Warg silhouette)
      return (
        <g transform={tf} fill={color}>
          <path d="M-6.8,8.4 L-5.8,-1.8 L-7.4,-8.6 L-2.6,-5.2 L1.4,-8.4 L2.8,-4.2 L8.8,-1.4 L8.0,1.6 L3.6,1.8 L7.0,3.2 L5.8,4.8 L2.4,3.8 L4.6,8.4 Z" />
          <circle cx={1.6} cy={-2.0} r={1.05} fill={cutout} />
        </g>
      );

    case 5: // Ghost — clean flowing spectral phantom with hollow eyes & drifting wispy tail
      return (
        <g transform={tf} fill={color}>
          <path d="M0.6,-9.2 C4.2,-9.2 6.4,-6.6 6.4,-2.8 C7.8,-1.8 9.0,-0.4 9.4,1.2 C7.6,1.0 6.4,1.6 5.4,2.8 C4.6,5.4 3.0,7.4 0.8,8.8 L1.4,6.0 C-0.4,8.0 -2.6,9.0 -5.0,8.8 L-3.2,6.2 C-5.6,7.6 -8.0,7.4 -9.6,6.0 C-7.2,4.4 -6.0,2.4 -5.4,-0.2 C-6.4,-0.2 -7.6,0.0 -8.6,0.6 C-7.6,-1.6 -6.2,-3.0 -4.8,-3.6 C-4.6,-6.8 -2.6,-9.2 0.6,-9.2 Z" />
          <ellipse cx={-1.2} cy={-4.4} rx={1.15} ry={1.5} fill={cutout} />
          <ellipse cx={2.4} cy={-4.4} rx={1.15} ry={1.5} fill={cutout} />
        </g>
      );

    default: {
      // Variable arb24 / Wave-3+ roster unit: iconic crest silhouette with unit letter.
      const letter = def?.ch ?? FALLBACK_UNIT_CHARS[unit] ?? "?";
      const isFly = !!def?.flying;
      const isRanged = (def?.range ?? 1) >= 2;
      return (
        <g transform={tf} fill={color}>
          {/* Heraldic crest / diamond body */}
          <path d="M0,-9.2 L7.6,-3.8 L5.8,6.8 L0,9.4 L-5.8,6.8 L-7.6,-3.8 Z" />
          {/* Wing flourishes for flying custom units */}
          {isFly && (
            <>
              <path d="M-7.4,-3.4 L-11.2,-6.8 L-9.6,-0.2 Z" />
              <path d="M7.4,-3.4 L11.2,-6.8 L9.6,-0.2 Z" />
            </>
          )}
          {/* Top crosshair dot for ranged custom units */}
          {isRanged && <circle cx={0} cy={-10.6} r={1.25} />}
          <text
            x={0}
            y={0.6}
            textAnchor="middle"
            dy="0.35em"
            fontSize={9.6}
            fontWeight={900}
            fill={cutout}
            style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif" }}
          >
            {letter}
          </text>
        </g>
      );
    }
  }
}

// ── Physical-Tile Stat Overlay Mini-Icons ───────────────────────────────────

const STAT_INK = "#111827";
const STAT_BAND_FILL = "rgba(255,255,255,0.88)";

/** Tiny staggered pair of footprints (standard movement). */
function FootprintsIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} fill={STAT_INK}>
      <ellipse cx={-1.0} cy={-0.95} rx={0.7} ry={1.2} transform="rotate(-10 -1.0 -0.95)" />
      <circle cx={-0.7} cy={0.75} r={0.5} />
      <ellipse cx={1.0} cy={-0.05} rx={0.7} ry={1.2} transform="rotate(10 1.0 -0.05)" />
      <circle cx={0.8} cy={1.65} r={0.5} />
    </g>
  );
}

/** Tiny pair of spread upward wings (flying movement). */
function WingsIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} fill={STAT_INK}>
      <path d="M-0.4,1.4 C-2.1,0.8 -2.7,-1.0 -1.5,-2.2 C-1.5,-1.0 -1.0,-0.2 -0.3,0.2 Z" />
      <path d="M0.4,1.4 C2.1,0.8 2.7,-1.0 1.5,-2.2 C1.5,-1.0 1.0,-0.2 0.3,0.2 Z" />
      <path d="M-0.3,1.8 C-1.4,1.5 -2.0,0.4 -1.7,-0.5 C-1.3,0.3 -0.8,0.8 -0.2,1.1 Z" />
      <path d="M0.3,1.8 C1.4,1.5 2.0,0.4 1.7,-0.5 C1.3,0.3 0.8,0.8 0.2,1.1 Z" />
    </g>
  );
}

/** Tiny shambling walker figure (lumbering movement). */
function LumberingIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} fill={STAT_INK} stroke={STAT_INK} strokeLinecap="round">
      <circle cx={0.3} cy={-1.7} r={0.62} stroke="none" />
      <path d="M0.2,-1.0 L-0.3,0.35 L-1.15,1.9 M-0.3,0.35 L1.05,1.9 M0.1,-0.5 L1.35,0.25 M0.1,-0.5 L-1.05,0.2" fill="none" strokeWidth={0.72} />
    </g>
  );
}

/** Two-hex spawn emblem (shaded hex -> curved arrow -> adjacent white hex). */
function SpawnHexIcon({ x, y }: { x: number; y: number }) {
  const hex = (cx: number, cy: number, r: number) =>
    Array.from({ length: 6 }, (_, k) => {
      const a = (Math.PI / 3) * k - Math.PI / 6;
      return `${(cx + r * Math.cos(a)).toFixed(2)},${(cy + r * Math.sin(a)).toFixed(2)}`;
    }).join(" ");
  return (
    <g transform={`translate(${x},${y})`}>
      <polygon points={hex(-1.95, -0.35, 1.8)} fill="#cbd5e1" stroke={STAT_INK} strokeWidth={0.5} />
      <polygon points={hex(1.95, -0.35, 1.8)} fill="#ffffff" stroke={STAT_INK} strokeWidth={0.5} />
      <path
        d="M-1.8,0.95 C-0.7,2.4 1.1,2.3 1.85,0.55"
        fill="none"
        stroke={STAT_INK}
        strokeWidth={0.82}
        strokeLinecap="round"
      />
      <path d="M1.05,0.65 L2.05,0.05 L2.3,1.15 Z" fill={STAT_INK} />
    </g>
  );
}

/** Diagonal sword icon (attack). */
function SwordIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} stroke={STAT_INK} fill={STAT_INK} strokeLinecap="round">
      <path d="M-1.6,-1.8 L1.5,1.4" strokeWidth={1.1} />
      <path d="M-2.0,-2.1 L-1.0,-1.9 L-1.8,-1.1 Z" stroke="none" />
      <path d="M-0.2,1.5 L1.5,-0.2" strokeWidth={0.82} />
      <circle cx={1.75} cy={1.7} r={0.48} stroke="none" />
    </g>
  );
}

/** Anchor icon (persistent defense). */
function AnchorIcon({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} fill="none" stroke={STAT_INK} strokeLinecap="round" strokeLinejoin="round">
      <circle cx={0} cy={-1.6} r={0.52} strokeWidth={0.62} />
      <line x1={0} y1={-1.05} x2={0} y2={1.85} strokeWidth={0.72} />
      <line x1={-1.05} y1={-0.35} x2={1.05} y2={-0.35} strokeWidth={0.62} />
      <path d="M-1.7,0.55 C-1.55,1.8 1.55,1.8 1.7,0.55" strokeWidth={0.72} />
      <path d="M-1.95,0.85 L-1.7,0.35 L-1.15,0.7" strokeWidth={0.52} />
      <path d="M1.95,0.85 L1.7,0.35 L1.15,0.7" strokeWidth={0.52} />
    </g>
  );
}

/** Solid heater shield icon (non-persistent defense). */
function ShieldIcon({ x, y }: { x: number; y: number }) {
  return (
    <path
      transform={`translate(${x},${y})`}
      d="M-1.6,-1.8 L1.6,-1.8 L1.6,-0.1 C1.6,1.1 0.68,1.85 0,2.15 C-0.68,1.85 -1.6,1.1 -1.6,-0.1 Z"
      fill={STAT_INK}
    />
  );
}

// ── Full Real-Life Hex Stat Overlay ─────────────────────────────────────────

export interface HexStatsOverlayProps {
  def: UnitDef;
  /** Hex tile radius (`r - 2.6`, ~18.4 at default `HEX_R = 21`). */
  tileR: number;
  /** Optional effective attack display string (after spells like Weaken/FreezeRay). */
  effAttack?: string;
  /** Optional effective defense (after spells like Shield/Protection). */
  effDefense?: number;
}

/** Physical-token-style stat overlay using flush translucent-white edge bands
 *  (clipped cleanly by the hex tile), matching the real-life Minions tokens:
 *  - Top band (buyable units): `$cost/rebate`
 *  - Mid-left tab: `speed` + movement icon (footprints / wings / walker)
 *  - Mid-right tab (`def.spawn`): two-hex curved-arrow spawn emblem
 *  - Bottom band: `atk` + sword, base `def` + anchor/shield */
export function HexStatsOverlay({ def, tileR, effAttack, effDefense }: HexStatsOverlayProps) {
  const s = tileR / 18.4;
  const atkStr = effAttack ?? formatUnitAttack(def);
  const defVal = effDefense ?? def.defense;
  const bothMoveIcons = !!def.flying && !!def.lumbering;
  const speedRight = bothMoveIcons ? -2.2 : -5.2;

  return (
    <g transform={s !== 1 ? `scale(${s})` : undefined}>
      {/* Flush top band: $cost/rebate (buyable units only) */}
      {def.cost > 0 && (
        <g>
          <rect x={-12.5} y={-16.2} width={25.0} height={5.7} fill={STAT_BAND_FILL} />
          <text
            x={0}
            y={-13.1}
            textAnchor="middle"
            dy="0.35em"
            fontSize={4.85}
            fontWeight={800}
            fill={STAT_INK}
            style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif", fontVariantNumeric: "tabular-nums" }}
          >
            ${def.cost}/{def.rebate}
          </text>
        </g>
      )}

      {/* Flush mid-left tab: speed + movement-type icon */}
      <g>
        <rect
          x={-18.8}
          y={1.2}
          width={18.8 + speedRight}
          height={5.6}
          rx={1.5}
          fill={STAT_BAND_FILL}
        />
        <text
          x={-14.2}
          y={4.1}
          textAnchor="start"
          dy="0.35em"
          fontSize={5.1}
          fontWeight={800}
          fill={STAT_INK}
          style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif" }}
        >
          {def.speed}
        </text>
        {bothMoveIcons ? (
          <>
            <WingsIcon x={-8.8} y={4.0} />
            <LumberingIcon x={-4.8} y={4.0} />
          </>
        ) : def.flying ? (
          <WingsIcon x={-8.4} y={4.0} />
        ) : def.lumbering ? (
          <LumberingIcon x={-8.4} y={4.0} />
        ) : (
          <FootprintsIcon x={-8.4} y={3.9} />
        )}
      </g>

      {/* Flush mid-right tab: two-hex spawn emblem */}
      {def.spawn && (
        <g>
          <rect x={5.8} y={1.2} width={13.0} height={5.6} rx={1.5} fill={STAT_BAND_FILL} />
          <SpawnHexIcon x={10.5} y={4.0} />
        </g>
      )}

      {/* Flush bottom band: attack + sword | defense + anchor/shield */}
      <g>
        <rect x={-13.0} y={9.8} width={26.0} height={6.4} fill={STAT_BAND_FILL} />
        <text
          x={-6.0}
          y={12.9}
          textAnchor="middle"
          dy="0.35em"
          fontSize={5.15}
          fontWeight={800}
          fill={STAT_INK}
          style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif" }}
        >
          {atkStr}
        </text>
        <SwordIcon x={-2.3} y={12.8} />
        <text
          x={2.6}
          y={12.9}
          textAnchor="middle"
          dy="0.35em"
          fontSize={defVal >= 10 ? 4.4 : 5.15}
          fontWeight={800}
          fill={effDefense !== undefined && effDefense !== def.defense ? "#0369a1" : STAT_INK}
          style={{ fontFamily: "ui-sans-serif, system-ui, sans-serif" }}
        >
          {defVal}
        </text>
        {def.persistent ? <AnchorIcon x={6.2} y={12.8} /> : <ShieldIcon x={6.2} y={12.8} />}
      </g>
    </g>
  );
}

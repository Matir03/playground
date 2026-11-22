/** Centralized keyboard shortcut registry and provider.
 *
 *  Wrap the application in `<ShortcutProvider>` and call `useShortcuts(defs)`
 *  from any active screen or modal. A single `window` keydown listener
 *  dispatches matching shortcuts (ignoring editable targets) while keeping
 *  `useRegisteredShortcuts()` synchronized for the `?` Shortcut Help Modal.
 */

import {
  createContext,
  createElement,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
  type ReactNode,
} from "react";

export interface ShortcutDef {
  key: string;
  label?: string;
  description: string;
  group?: string;
  when?: boolean;
  shift?: boolean;
  ctrlOrMeta?: boolean;
  preventDefault?: boolean;
  handler: (e: KeyboardEvent) => void;
}

export interface RegisteredShortcut {
  key: string;
  label: string;
  description: string;
  group: string;
}

export function isEditableTarget(target: EventTarget | null): boolean {
  if (!target) return false;
  const el =
    target instanceof HTMLElement
      ? target
      : target instanceof Node
        ? target.parentElement
        : null;
  if (!el) return false;
  const tag = el.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (el.isContentEditable) return true;
  if (el.closest("[contenteditable]:not([contenteditable='false'])")) return true;
  return false;
}

const KEY_LABELS: Record<string, string> = {
  ArrowLeft: "←",
  ArrowRight: "→",
  ArrowUp: "↑",
  ArrowDown: "↓",
  Escape: "Esc",
  Enter: "Enter",
  Backspace: "⌫",
  " ": "Space",
  Space: "Space",
};

function formatShortcutLabel(def: ShortcutDef): string {
  if (def.label) return def.label;
  const base = KEY_LABELS[def.key] ?? (def.key.length === 1 ? def.key.toUpperCase() : def.key);
  const parts: string[] = [];
  if (def.ctrlOrMeta) parts.push("Ctrl/⌘");
  if (def.shift) parts.push("Shift");
  parts.push(base);
  return parts.join("+");
}

function matchesShortcut(e: KeyboardEvent, def: ShortcutDef): boolean {
  if (def.when === false) return false;
  if (e.altKey) return false;

  const hasCtrlOrMeta = e.ctrlKey || e.metaKey;
  if (def.ctrlOrMeta) {
    if (!hasCtrlOrMeta) return false;
  } else if (hasCtrlOrMeta) {
    return false;
  }

  const targetKey = def.key;
  if (targetKey === "Space") {
    if (e.key !== " ") return false;
    return def.shift !== undefined ? e.shiftKey === def.shift : !e.shiftKey;
  }

  if (targetKey.length === 1) {
    const isLetter = /^[a-zA-Z]$/.test(targetKey);
    if (isLetter) {
      if (e.key.toLowerCase() !== targetKey.toLowerCase()) return false;
      if (def.shift !== undefined) return e.shiftKey === def.shift;
      const expectsUpper = targetKey === targetKey.toUpperCase() && targetKey !== targetKey.toLowerCase();
      return expectsUpper ? e.shiftKey : !e.shiftKey;
    }
    if (e.key !== targetKey) return false;
    if (def.shift !== undefined && e.shiftKey !== def.shift) return false;
    return true;
  }

  if (e.key.toLowerCase() !== targetKey.toLowerCase()) return false;
  return def.shift !== undefined ? e.shiftKey === def.shift : !e.shiftKey;
}

function toRegisteredMeta(defs: ShortcutDef[]): RegisteredShortcut[] {
  const out: RegisteredShortcut[] = [];
  for (const def of defs) {
    if (def.when === false) continue;
    out.push({
      key: def.key,
      label: formatShortcutLabel(def),
      description: def.description,
      group: def.group ?? "General",
    });
  }
  return out;
}

function serializeMeta(meta: RegisteredShortcut[]): string {
  return meta.map((m) => `${m.group}\0${m.key}\0${m.label}\0${m.description}`).join("\n");
}

interface RegistryEntry {
  defsRef: MutableRefObject<ShortcutDef[]>;
  meta: RegisteredShortcut[];
  sig: string;
}

interface ShortcutActions {
  register: (id: number, defsRef: MutableRefObject<ShortcutDef[]>, meta: RegisteredShortcut[], sig: string) => void;
  unregister: (id: number) => void;
}

/** Stable `{ register, unregister }`: never changes identity, so consumers
 *  (every `useShortcuts` caller) do not re-render when the registry changes. */
const ShortcutActionsContext = createContext<ShortcutActions | null>(null);
/** The registered shortcut list, consumed only by `useRegisteredShortcuts`. */
const ShortcutListContext = createContext<RegisteredShortcut[] | null>(null);

let nextRegistrationId = 1;

export function ShortcutProvider({ children }: { children: ReactNode }) {
  const entriesRef = useRef<Map<number, RegistryEntry>>(new Map());
  const [version, setVersion] = useState(0);

  const register = useCallback(
    (id: number, defsRef: MutableRefObject<ShortcutDef[]>, meta: RegisteredShortcut[], sig: string) => {
      const prev = entriesRef.current.get(id);
      entriesRef.current.set(id, { defsRef, meta, sig });
      if (!prev || prev.sig !== sig) {
        setVersion((v) => v + 1);
      }
    },
    [],
  );

  const unregister = useCallback((id: number) => {
    if (entriesRef.current.delete(id)) {
      setVersion((v) => v + 1);
    }
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (isEditableTarget(e.target)) return;

      const entries = Array.from(entriesRef.current.values());
      for (let i = entries.length - 1; i >= 0; i--) {
        const defs = entries[i].defsRef.current;
        for (const def of defs) {
          if (matchesShortcut(e, def)) {
            if (def.preventDefault !== false) {
              e.preventDefault();
            }
            def.handler(e);
            return;
          }
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const registered = useMemo(() => {
    const out: RegisteredShortcut[] = [];
    for (const entry of entriesRef.current.values()) {
      for (const item of entry.meta) {
        out.push(item);
      }
    }
    return out;
    // `version` tracks mutations to `entriesRef.current`.
  }, [version]);

  const actions = useMemo<ShortcutActions>(() => ({ register, unregister }), [register, unregister]);

  return createElement(
    ShortcutActionsContext.Provider,
    { value: actions },
    createElement(ShortcutListContext.Provider, { value: registered }, children),
  );
}

export function useShortcuts(defs: ShortcutDef[]): void {
  const ctx = useContext(ShortcutActionsContext);
  const idRef = useRef<number | null>(null);
  if (idRef.current === null) {
    idRef.current = nextRegistrationId++;
  }
  const defsRef = useRef<ShortcutDef[]>(defs);
  defsRef.current = defs;

  const meta = toRegisteredMeta(defs);
  const sig = serializeMeta(meta);

  useEffect(() => {
    if (!ctx) return;
    const id = idRef.current!;
    ctx.register(id, defsRef, meta, sig);
  }, [ctx, sig]);

  useEffect(() => {
    if (!ctx) return;
    const id = idRef.current!;
    return () => ctx.unregister(id);
  }, [ctx]);

  // Fallback listener if a component calls `useShortcuts` outside a `<ShortcutProvider>`.
  useEffect(() => {
    if (ctx) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (isEditableTarget(e.target)) return;
      for (const def of defsRef.current) {
        if (matchesShortcut(e, def)) {
          if (def.preventDefault !== false) {
            e.preventDefault();
          }
          def.handler(e);
          return;
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [ctx]);
}

const EMPTY: RegisteredShortcut[] = [];

export function useRegisteredShortcuts(): RegisteredShortcut[] {
  return useContext(ShortcutListContext) ?? EMPTY;
}

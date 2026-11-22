/** Lightweight URL query-parameter state utilities with history sync.
 *
 *  All views share one internal change event alongside `popstate`, so
 *  programmatic updates via `setUrlParams` and browser Back/Forward navigation
 *  notify every subscribed component consistently.
 */

const URL_CHANGE_EVENT = "playground:urlchange";

export interface SetUrlParamsOptions {
  /** Use `history.replaceState` instead of `history.pushState`. */
  replace?: boolean;
  /** Drop existing parameters not present in `patch`. */
  clearOthers?: boolean;
}

export function getUrlParam(key: string): string | null {
  if (typeof window === "undefined") return null;
  return new URLSearchParams(window.location.search).get(key);
}

export function getAllUrlParams(): Record<string, string> {
  if (typeof window === "undefined") return {};
  const out: Record<string, string> = {};
  for (const [k, v] of new URLSearchParams(window.location.search).entries()) {
    out[k] = v;
  }
  return out;
}

export function setUrlParams(
  patch: Record<string, string | number | null | undefined>,
  opts?: SetUrlParamsOptions,
): void {
  if (typeof window === "undefined") return;
  const params = opts?.clearOthers
    ? new URLSearchParams()
    : new URLSearchParams(window.location.search);

  for (const [k, v] of Object.entries(patch)) {
    if (v === null || v === undefined || v === "") {
      params.delete(k);
    } else {
      params.set(k, String(v));
    }
  }

  const qs = params.toString();
  const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ""}${window.location.hash}`;
  const currentUrl = `${window.location.pathname}${window.location.search}${window.location.hash}`;
  if (nextUrl === currentUrl) return;

  if (opts?.replace) {
    window.history.replaceState(null, "", nextUrl);
  } else {
    window.history.pushState(null, "", nextUrl);
  }
  window.dispatchEvent(new Event(URL_CHANGE_EVENT));
}

export function onUrlChange(cb: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  window.addEventListener("popstate", cb);
  window.addEventListener(URL_CHANGE_EVENT, cb);
  return () => {
    window.removeEventListener("popstate", cb);
    window.removeEventListener(URL_CHANGE_EVENT, cb);
  };
}

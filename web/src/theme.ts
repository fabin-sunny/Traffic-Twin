import { icon } from "./icons";

export function bindThemeToggle(): void {
  const root = document.documentElement;
  const button = document.getElementById("theme-toggle")!;
  const browserTheme = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')!;
  const preference = matchMedia("(prefers-color-scheme: dark)");
  let explicit = false;
  try {
    explicit = ["light", "dark"].includes(localStorage.getItem("kochi-twin-theme") ?? "");
  } catch {}

  function apply(dark: boolean) {
    root.dataset.theme = dark ? "dark" : "light";
    button.setAttribute("aria-pressed", String(dark));
    button.title = dark ? "Switch to light theme" : "Switch to dark theme";
    button.innerHTML = icon(dark ? "sun" : "moon");
    browserTheme.content = getComputedStyle(root).getPropertyValue("--bg").trim();
    window.dispatchEvent(new Event("themechange"));
  }
  button.addEventListener("click", () => {
    explicit = true;
    apply(root.dataset.theme !== "dark");
    try {
      localStorage.setItem("kochi-twin-theme", root.dataset.theme!);
    } catch {}
  });
  preference.addEventListener("change", () => {
    if (!explicit) apply(preference.matches);
  });
  apply(root.dataset.theme === "dark");
}

// Read canvas colors only on a theme change. SVG and HTML use the same CSS variables directly.
export function canvasColors() {
  const style = getComputedStyle(document.documentElement);
  const color = (token: string) => style.getPropertyValue(token).trim();
  return {
    panel: color("--panel"),
    grid: color("--line"),
    text: color("--muted"),
    ai: color("--lime"),
    fixed: color("--amber"),
    mapGround: color("--map-ground"),
    mapRoad: color("--map-road"),
  };
}

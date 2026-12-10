const paths: Record<string, string> = {
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M19 5l-1.5 1.5m-11 11L5 19"/>',
  moon: '<path d="M20.7 14.4A8.8 8.8 0 0 1 9.6 3.3a9 9 0 1 0 11.1 11.1Z"/>',
  book: '<path d="M3 4h6q3 0 3 3 0-3 3-3h6v15h-6q-3 0-3 2 0-2-3-2H3zM12 7v14"/>',
  pin: '<path d="M19 10c0 5-7 11-7 11S5 15 5 10a7 7 0 1 1 14 0Z"/><circle cx="12" cy="10" r="2"/>',
  aperture: '<path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10"/>',
  split: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M12 4v16"/>',
  sliders:
    '<path d="M4 6h8m4 0h4M4 12h2m4 0h10M4 18h9m4 0h3"/><circle cx="14" cy="6" r="2"/><circle cx="8" cy="12" r="2"/><circle cx="15" cy="18" r="2"/>',
  signal:
    '<rect x="7" y="2" width="10" height="17" rx="3"/><path d="M12 19v3"/><circle cx="12" cy="6" r="1"/><circle cx="12" cy="10.5" r="1"/><circle cx="12" cy="15" r="1"/>',
  camera: '<rect x="2" y="6" width="14" height="13" rx="2"/><path d="m16 10 6-3v11l-6-3z"/>',
  pause: '<path d="M8 5v14m8-14v14" stroke-width="4"/>',
  play: '<path d="m7 4 13 8-13 8z" fill="currentColor"/>',
  reset: '<path d="M4 11a8 8 0 1 1 2 6M4 4v7h7"/>',
  shuffle:
    '<path d="M3 6h3c4 0 8 12 12 12h3m-4-4 4 4-4 3M3 18h3c2 0 4-3 5-5m3-5c1-1 2-2 4-2h3m-4-3 4 3-4 4"/>',
  link: '<path d="m10 13 4-4m-5 7-2 2a4 4 0 0 1-6-6l5-5a4 4 0 0 1 6 0m0 9a4 4 0 0 0 6 0l4-4a4 4 0 0 0-6-6l-2 2"/>',
};
export function icon(name: string): string {
  return '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24">' + paths[name] + "</svg>";
}
export function mountIcons(): void {
  document
    .querySelectorAll<HTMLElement>("[data-icon]")
    .forEach((el) => (el.outerHTML = icon(el.dataset.icon!)));
}

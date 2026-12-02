// The section menu (☰, top right) and the "back to the game" button (bottom right), after the ones on
// johnnygoodlad.dev (Stylish Portfolio's sidebar and scroll-to-top). The markup is in index.html.

/** An id for a heading, from its words: "The two targets" → "nerd-the-two-targets". */
export function topicId(text: string): string {
  const slug = text
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
  return `nerd-${slug}`;
}

export function mountNav(): void {
  const toggle = document.querySelector<HTMLButtonElement>(".menu-toggle");
  const sidebar = document.querySelector<HTMLElement>("#sidebar-wrapper");
  if (toggle && sidebar) mountMenu(toggle, sidebar);
  const jump = document.querySelector<HTMLElement>(".scroll-to-top");
  const target = document.querySelector<HTMLElement>("#play");
  if (jump && target) mountJump(jump, target);
}

function mountMenu(toggle: HTMLButtonElement, sidebar: HTMLElement): void {
  // The "I'm a Nerd" topics, listed under it from that section's own headings, so the menu always
  // matches their wording.
  const nerdItem = sidebar.querySelector("[data-topics]");
  if (nerdItem) {
    let after: Element = nerdItem;
    for (const heading of document.querySelectorAll<HTMLElement>("#nerd .topic")) {
      const text = heading.textContent?.trim() ?? "";
      if (!heading.id) heading.id = topicId(text);
      const li = document.createElement("li");
      li.className = "sidebar-nav-item sidebar-nav-subitem";
      const a = document.createElement("a");
      a.href = `#${heading.id}`;
      a.textContent = text;
      li.append(a);
      after.after(li);
      after = li;
    }
  }

  const isOpen = (): boolean => sidebar.classList.contains("active");
  const setOpen = (open: boolean): void => {
    sidebar.classList.toggle("active", open);
    toggle.classList.toggle("active", open);
    toggle.setAttribute("aria-expanded", String(open));
    toggle.setAttribute("aria-label", open ? "Close the menu" : "Open the menu");
  };
  toggle.addEventListener("click", () => setOpen(!isOpen()));
  // A chosen section closes the menu (the portfolio's stays open; here it would cover the page).
  sidebar.addEventListener("click", (e) => {
    if ((e.target as Element).closest("a")) setOpen(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && isOpen()) {
      setOpen(false);
      toggle.focus();
    }
  });
}

function mountJump(jump: HTMLElement, target: HTMLElement): void {
  // Shown only below the start of the game, so its up arrow always moves the page up.
  const update = (): void => {
    jump.classList.toggle("visible", window.scrollY > target.offsetTop + 100);
  };
  window.addEventListener("scroll", update, { passive: true });
  window.addEventListener("resize", update);
  update();
}

/* Minimal Vanilla JS for Reading Progress, Sticky TOC, Native Lightbox & Signings Filter */

(function () {
  "use strict";

  /* 1. Top 2px Reading Progress Bar */
  const progressBar = document.getElementById("reading-progress");
  function updateProgress() {
    if (!progressBar) return;
    const scrollTop = window.scrollY || document.documentElement.scrollTop;
    const docHeight =
      document.documentElement.scrollHeight - document.documentElement.clientHeight;
    const pct = docHeight > 0 ? Math.min(100, Math.max(0, (scrollTop / docHeight) * 100)) : 0;
    progressBar.style.width = pct.toFixed(2) + "%";
  }
  window.addEventListener("scroll", updateProgress, { passive: true });
  window.addEventListener("resize", updateProgress, { passive: true });
  updateProgress();

  /* 2. Estimated Reading Time */
  const articleEl = document.querySelector(".article-body");
  const readTimeEl = document.getElementById("toc-readtime");
  if (articleEl && readTimeEl) {
    const words = (articleEl.textContent || "").trim().split(/\s+/).filter(Boolean).length;
    const mins = Math.max(5, Math.round(words / 220));
    readTimeEl.textContent = mins + " min read · 9 figures";
  }

  /* 3. Sticky TOC Active Section Highlight via IntersectionObserver */
  const sections = Array.from(document.querySelectorAll(".article-section[id]"));
  const tocLinks = Array.from(document.querySelectorAll(".toc-sidebar .toc-link"));
  if (sections.length && tocLinks.length && "IntersectionObserver" in window) {
    const linkById = new Map(
      tocLinks.map((a) => [a.getAttribute("href").replace(/^#/, ""), a])
    );

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0) {
          const activeId = visible[0].target.id;
          tocLinks.forEach((l) => l.classList.remove("is-active"));
          const activeLink = linkById.get(activeId);
          if (activeLink) activeLink.classList.add("is-active");
        }
      },
      { rootMargin: "-12% 0px -70% 0px", threshold: 0.01 }
    );
    sections.forEach((sec) => observer.observe(sec));
  }

  /* 4. Native Lightbox for Dark-Mode Data Plates */
  const lightbox = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbLabel = document.getElementById("lightbox-label");
  const lbCaption = document.getElementById("lightbox-caption");
  const lbClose = document.getElementById("lightbox-close");

  function openLightbox(imgEl) {
    if (!lightbox || !lbImg) return;
    const figure = imgEl.closest(".data-plate");
    const plateId = figure ? figure.querySelector(".plate-id") : null;
    const caption = figure ? figure.querySelector(".plate-caption") : null;

    lbImg.src = imgEl.currentSrc || imgEl.src;
    lbImg.alt = imgEl.alt || "";
    if (lbLabel) lbLabel.textContent = plateId ? plateId.textContent : "DATA PLATE";
    if (lbCaption) lbCaption.textContent = caption ? caption.textContent.trim() : imgEl.alt || "";

    lightbox.classList.add("is-open");
    lightbox.setAttribute("aria-hidden", "false");
    document.body.style.overflow = "hidden";
    if (lbClose) lbClose.focus();
  }

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.classList.remove("is-open");
    lightbox.setAttribute("aria-hidden", "true");
    document.body.style.overflow = "";
  }

  document.querySelectorAll(".plate-frame img").forEach((img) => {
    img.setAttribute("tabindex", "0");
    img.addEventListener("click", () => openLightbox(img));
    img.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        openLightbox(img);
      }
    });
  });

  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (ev) => {
      if (ev.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && lightbox && lightbox.classList.contains("is-open")) {
      closeLightbox();
    }
  });

  /* 5. Signings Table Window Filter Tabs (All · 2025/26 · 2026/27) */
  const filterTabs = Array.from(document.querySelectorAll(".filter-tab[data-window]"));
  const signingRows = Array.from(document.querySelectorAll("#signings-table tbody tr[data-window]"));

  if (filterTabs.length && signingRows.length) {
    filterTabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const selected = btn.getAttribute("data-window");
        filterTabs.forEach((b) => {
          const isActive = b === btn;
          b.classList.toggle("is-active", isActive);
          b.setAttribute("aria-selected", String(isActive));
        });
        signingRows.forEach((row) => {
          const matches = selected === "all" || row.getAttribute("data-window") === selected;
          row.classList.toggle("is-hidden", !matches);
        });
      });
    });
  }
})();

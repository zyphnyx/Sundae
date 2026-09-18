(() => {
  "use strict";

  document.documentElement.classList.add("js");

  const slides = Array.from(document.querySelectorAll("#slides > .slide"));
  const prevButton = document.querySelector('[data-action="previous-slide"]');
  const nextButton = document.querySelector('[data-action="next-slide"]');
  const fullscreenButton = document.querySelector('[data-action="fullscreen"]');
  const helpButton = document.querySelector('[data-action="help"]');
  const helpDialog = document.querySelector("#help-dialog");
  const architectureDialog = document.querySelector("#architecture-dialog");
  const counter = document.querySelector("#slide-counter");
  const progressNav = document.querySelector("#progress-nav");
  const liveRegion = document.querySelector("#slide-announcer");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let activeIndex = 0;
  let touchStartX = 0;
  let touchStartY = 0;

  if (!slides.length) return;

  const clampIndex = (value) => Math.min(slides.length - 1, Math.max(0, value));

  const pageNumberFor = (slide, index) => slide?.dataset.page || String(index).padStart(2, "0");

  function indexFromHash() {
    const match = window.location.hash.match(/^#(?:story|slide)-(\d+)$/);
    if (!match) return 0;
    return clampIndex(Number.parseInt(match[1], 10));
  }

  function buildProgress() {
    const fragment = document.createDocumentFragment();
    slides.forEach((slide, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "progress-dot";
      button.dataset.slideIndex = String(index);
      button.setAttribute("aria-label", `ไปสไลด์ ${pageNumberFor(slide, index)}: ${slide.dataset.title || ""}`);
      fragment.appendChild(button);
    });
    progressNav.appendChild(fragment);
  }

  function updateProgress() {
    const dots = progressNav.querySelectorAll(".progress-dot");
    dots.forEach((dot, index) => {
      if (index === activeIndex) {
        dot.setAttribute("aria-current", "step");
      } else {
        dot.removeAttribute("aria-current");
      }
    });
    counter.textContent = `${pageNumberFor(slides[activeIndex], activeIndex)} / ${pageNumberFor(slides[slides.length - 1], slides.length - 1)}`;
    prevButton.disabled = activeIndex === 0;
    nextButton.disabled = activeIndex === slides.length - 1;
  }

  function showSlide(index, options = {}) {
    const nextIndex = clampIndex(index);
    const previousSlide = slides[activeIndex];
    const nextSlide = slides[nextIndex];

    previousSlide.classList.remove("is-active");
    previousSlide.setAttribute("aria-hidden", "true");
    nextSlide.classList.add("is-active");
    nextSlide.setAttribute("aria-hidden", "false");
    activeIndex = nextIndex;
    updateProgress();

    if (!options.fromHash) {
      history.replaceState(null, "", `#story-${pageNumberFor(nextSlide, nextIndex)}`);
    }

    const title = nextSlide.dataset.title || `สไลด์ ${activeIndex + 1}`;
    document.title = `${title} · Sundae`;
    liveRegion.textContent = `สไลด์ ${pageNumberFor(nextSlide, nextIndex)} จาก ${pageNumberFor(slides[slides.length - 1], slides.length - 1)}: ${title}`;

    const autofocus = nextSlide.querySelector("[data-slide-focus]");
    if (options.focus && autofocus) {
      autofocus.focus({ preventScroll: true });
    }
  }

  function nextSlide() {
    if (activeIndex < slides.length - 1) showSlide(activeIndex + 1);
  }

  function previousSlide() {
    if (activeIndex > 0) showSlide(activeIndex - 1);
  }

  function openDialog(dialog) {
    if (!dialog) return;
    if (typeof dialog.showModal === "function") {
      dialog.showModal();
    } else {
      dialog.setAttribute("open", "");
    }
  }

  function closeDialog(dialog) {
    if (!dialog) return;
    if (typeof dialog.close === "function") {
      dialog.close();
    } else {
      dialog.removeAttribute("open");
    }
  }

  async function toggleFullscreen() {
    try {
      if (!document.fullscreenElement) {
        await document.documentElement.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch (error) {
      fullscreenButton.dataset.state = "error";
      fullscreenButton.setAttribute("aria-label", "เบราว์เซอร์ไม่อนุญาตโหมดเต็มจอ");
      window.setTimeout(() => {
        delete fullscreenButton.dataset.state;
        fullscreenButton.setAttribute("aria-label", "เปิดหรือปิดโหมดเต็มจอ");
      }, 1800);
    }
  }

  function cyclePipeline(button) {
    const pipeline = document.querySelector("#ingestion-pipeline");
    if (!pipeline) return;
    const max = Number.parseInt(pipeline.dataset.maxStep || "8", 10);
    const current = Number.parseInt(pipeline.dataset.step || "0", 10);
    const next = current >= max ? 0 : current + 1;
    pipeline.dataset.step = String(next);
    button.textContent = next === 0 ? "ไล่กระบวนการทีละด่าน" : `ด่าน ${next} / ${max}`;
    button.dataset.state = next === max ? "success" : "loading";
    if (next === 0) delete button.dataset.state;
  }

  function chooseCanonicalSource(button) {
    const source = button.dataset.source;
    const group = button.closest("[data-source-tabs]");
    if (!source || !group) return;
    group.querySelectorAll("[data-source]").forEach((tab) => {
      tab.setAttribute("aria-selected", String(tab === button));
    });
    document.querySelectorAll("[data-source-line]").forEach((line) => {
      line.dataset.source = line.dataset.sourceLine === source ? "active" : "inactive";
    });
    const label = document.querySelector("#canonical-source-label");
    const sourceNames = {
      pymupdf: "แหล่งหลัก: PyMuPDF",
      pdfplumber: "แหล่งกู้ข้อความ: pdfplumber",
      ocr: "OCR: PP-OCRv5 Thai",
      canonical: "ข้อมูลกลาง: รวมผลแล้ว",
    };
    if (label) label.textContent = sourceNames[source] || source;
  }

  function toggleParentExpansion(button) {
    const stage = document.querySelector("#retrieval-stage");
    if (!stage) return;
    const expanded = stage.dataset.expanded !== "true";
    stage.dataset.expanded = String(expanded);
    button.setAttribute("aria-pressed", String(expanded));
    button.textContent = expanded ? "ย่อกลับเป็นส่วนเล็ก" : "ขยายดูบริบทใหญ่";
    button.dataset.state = expanded ? "success" : "";
  }

  function chooseRetrievalMode(button) {
    const mode = button.dataset.retrievalMode;
    const group = button.closest("[data-retrieval-tabs]");
    if (!mode || !group) return;
    group.querySelectorAll("[data-retrieval-mode]").forEach((tab) => {
      tab.setAttribute("aria-selected", String(tab === button));
    });
    const lexical = document.querySelector("#lexical-signal");
    const caption = document.querySelector("#retrieval-mode-caption");
    if (lexical) lexical.hidden = mode === "dense";
    if (caption) {
      caption.textContent = mode === "dense"
        ? "ค้นด้วยเวกเตอร์: ใช้ความหมายของคำถาม"
        : "ค้นหาแบบผสม: ใช้ทั้งความหมายและคำตรง ก่อนตรวจหลักฐาน";
    }
  }

  function cycleCrash(button) {
    const stage = document.querySelector("#crash-stage");
    if (!stage) return;
    const current = Number.parseInt(stage.dataset.phase || "0", 10);
    const next = current >= 4 ? 0 : current + 1;
    stage.dataset.phase = String(next);
    const labels = ["จำลอง worker ล้ม", "Worker A รับงาน", "Lease หมดอายุ", "Worker B รับช่วง", "เผยแพร่ Run B สำเร็จ"];
    button.textContent = labels[next];
    button.dataset.state = next === 4 ? "success" : next > 0 ? "loading" : "";
  }

  function toggleQueue(button) {
    const stage = document.querySelector("#queue-stage");
    const code = document.querySelector("#queue-code");
    const message = document.querySelector("#queue-message");
    if (!stage || !code || !message) return;
    const limited = stage.dataset.state !== "limited";
    stage.dataset.state = limited ? "limited" : "accepted";
    code.textContent = limited ? "429" : "202";
    message.textContent = limited
      ? "INGESTION_ORG_QUEUE_FULL · Retry-After"
      : "Org B ยังรับงานได้ · global capacity ยังเหลือ";
    button.textContent = limited ? "ทดสอบ Org B ต่อ" : "ทำให้ Org A เต็ม";
    button.dataset.state = limited ? "error" : "success";
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;

    const action = button.dataset.action;
    if (action === "previous-slide") previousSlide();
    if (action === "next-slide") nextSlide();
    if (action === "fullscreen") toggleFullscreen();
    if (action === "help") openDialog(helpDialog);
    if (action === "close-dialog") closeDialog(button.closest("dialog"));
    if (action === "open-architecture") openDialog(architectureDialog);
    if (action === "cycle-pipeline") cyclePipeline(button);
    if (action === "toggle-parent") toggleParentExpansion(button);
    if (action === "cycle-crash") cycleCrash(button);
    if (action === "toggle-queue") toggleQueue(button);
    if (button.dataset.source) chooseCanonicalSource(button);
    if (button.dataset.retrievalMode) chooseRetrievalMode(button);
    if (button.hasAttribute("data-slide-index")) {
      showSlide(Number.parseInt(button.dataset.slideIndex, 10));
    }
  });

  document.addEventListener("keydown", (event) => {
    const activeElement = document.activeElement;
    const interactive = activeElement && /^(BUTTON|INPUT|TEXTAREA|SELECT|SUMMARY)$/.test(activeElement.tagName);
    const dialogOpen = document.querySelector("dialog[open]");

    if (event.key === "?" && !interactive) {
      event.preventDefault();
      openDialog(helpDialog);
      return;
    }

    if (event.key.toLowerCase() === "f" && !interactive && !dialogOpen) {
      event.preventDefault();
      toggleFullscreen();
      return;
    }

    if (dialogOpen) return;
    if (interactive && [" ", "Enter"].includes(event.key)) return;

    if (["ArrowRight", "PageDown", " "].includes(event.key)) {
      event.preventDefault();
      nextSlide();
    }
    if (["ArrowLeft", "PageUp"].includes(event.key)) {
      event.preventDefault();
      previousSlide();
    }
    if (event.key === "Home") {
      event.preventDefault();
      showSlide(0);
    }
    if (event.key === "End") {
      event.preventDefault();
      showSlide(slides.length - 1);
    }
  });

  document.addEventListener("touchstart", (event) => {
    const touch = event.changedTouches[0];
    touchStartX = touch.clientX;
    touchStartY = touch.clientY;
  }, { passive: true });

  document.addEventListener("touchend", (event) => {
    const touch = event.changedTouches[0];
    const deltaX = touch.clientX - touchStartX;
    const deltaY = touch.clientY - touchStartY;
    if (Math.abs(deltaX) < 52 || Math.abs(deltaX) < Math.abs(deltaY) * 1.2) return;
    if (deltaX < 0) nextSlide();
    if (deltaX > 0) previousSlide();
  }, { passive: true });

  window.addEventListener("hashchange", () => showSlide(indexFromHash(), { fromHash: true }));

  document.addEventListener("fullscreenchange", () => {
    fullscreenButton.setAttribute("aria-pressed", String(Boolean(document.fullscreenElement)));
  });

  [helpDialog, architectureDialog].forEach((dialog) => {
    dialog?.addEventListener("click", (event) => {
      if (event.target === dialog) closeDialog(dialog);
    });
  });

  reducedMotion.addEventListener?.("change", () => {
    document.documentElement.dataset.reducedMotion = String(reducedMotion.matches);
  });

  buildProgress();
  slides.forEach((slide) => slide.setAttribute("aria-hidden", "true"));
  showSlide(indexFromHash(), { fromHash: true });
})();

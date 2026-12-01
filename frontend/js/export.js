// Image export (SVG and PNG) for the tree and scatter views.
// Computed styles are inlined so the exported file looks like the screen.
// The "light" theme swaps to a white background with dark text for print.
const Exporter = {
  STYLE_PROPS: [
    "fill", "fill-opacity", "stroke", "stroke-width", "stroke-opacity", "stroke-dasharray",
    "opacity", "font-size", "font-family", "font-weight", "font-style", "display", "paint-order",
  ],

  _clone(svgEl, theme, title) {
    const body = document.body;
    const prevPrint = body.classList.contains("print-theme");
    if (theme === "light") body.classList.add("print-theme");
    else body.classList.remove("print-theme");

    const rect = svgEl.getBoundingClientRect();
    const width = Math.round(rect.width), height = Math.round(rect.height);
    const clone = svgEl.cloneNode(true);
    const srcEls = svgEl.querySelectorAll("*");
    const dstEls = clone.querySelectorAll("*");
    srcEls.forEach((src, i) => {
      const cs = getComputedStyle(src);
      const style = this.STYLE_PROPS.map((p) => `${p}:${cs.getPropertyValue(p)}`).join(";");
      dstEls[i].setAttribute("style", style);
    });
    const bg = getComputedStyle(svgEl.closest(".view-panel") || body).backgroundColor;

    if (prevPrint) body.classList.add("print-theme");
    else body.classList.remove("print-theme");

    // drop interaction-only elements (brush overlay, collapse badges)
    clone.querySelectorAll(".brush-layer, .collapse-badge").forEach((n) => n.remove());

    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", width);
    clone.setAttribute("height", height);
    clone.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const bgRect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    bgRect.setAttribute("width", "100%");
    bgRect.setAttribute("height", "100%");
    bgRect.setAttribute("fill", theme === "light" ? "#ffffff" : bg);
    clone.insertBefore(bgRect, clone.firstChild);
    if (title) {
      const t = document.createElementNS("http://www.w3.org/2000/svg", "title");
      t.textContent = title;
      clone.insertBefore(t, clone.firstChild);
    }
    return { clone, width, height };
  },

  _download(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },

  svgString(svgEl, theme = "light", title = "") {
    const { clone } = this._clone(svgEl, theme, title);
    return new XMLSerializer().serializeToString(clone);
  },

  exportSvg(svgEl, filename, theme = "light", title = "") {
    const blob = new Blob([this.svgString(svgEl, theme, title)], { type: "image/svg+xml" });
    this._download(blob, filename);
  },

  // scale 3 gives roughly 300 dpi for a figure printed about 3 inches wide
  exportPng(svgEl, filename, theme = "light", scale = 3, title = "") {
    const { clone, width, height } = this._clone(svgEl, theme, title);
    const str = new XMLSerializer().serializeToString(clone);
    const img = new Image();
    return new Promise((resolve, reject) => {
      img.onload = () => {
        const canvas = document.createElement("canvas");
        canvas.width = width * scale;
        canvas.height = height * scale;
        const ctx = canvas.getContext("2d");
        ctx.scale(scale, scale);
        ctx.drawImage(img, 0, 0, width, height);
        canvas.toBlob((blob) => { this._download(blob, filename); resolve(blob); }, "image/png");
      };
      img.onerror = reject;
      img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(str);
    });
  },
};

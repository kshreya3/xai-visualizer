// Scatter Projection View (SPV)
//  - points colored by black-box class, model confidence, or surrogate deviation
//  - instance labels can be toggled on/off
//  - zoom/pan, brush selection, click selection (linked to the tree)
const SCATTER_TRANSITION_MS = 600;

class ScatterView {
  constructor(svgId, tooltipId) {
    this.svg = d3.select(svgId);
    this.tooltip = d3.select(tooltipId);
    this.onSelectIndices = null; // callback(indices[])
    this.points = [];
    this.colorMode = "class"; // class | confidence | deviation
    this.showLabels = false;
    this.g = this.svg.append("g");
    this.pointsLayer = this.g.append("g").attr("class", "points-layer");
    this.labelsLayer = this.g.append("g").attr("class", "labels-layer");

    this.zoom = d3.zoom().scaleExtent([0.3, 20]).on("zoom", (event) => {
      this.g.attr("transform", event.transform);
    });
    this.svg.call(this.zoom);

    this.brush = d3.brush().on("start brush end", (event) => this._onBrush(event));
    this.brushLayer = this.svg.append("g").attr("class", "brush-layer");

    // P(bad) from 0 to 1, good color to bad color through a neutral middle
    this.confidenceScale = (p) => d3.interpolateRgbBasis([
      this._cssVar("--good"), this._cssVar("--neutral"), this._cssVar("--bad"),
    ])(p);
  }

  _cssVar(name) {
    return getComputedStyle(document.body).getPropertyValue(name).trim();
  }

  _size() {
    const node = this.svg.node();
    const rect = node.getBoundingClientRect();
    return { width: rect.width || 400, height: rect.height || 300 };
  }

  setColorMode(mode) {
    this.colorMode = mode;
    this._restyle();
  }

  setShowLabels(show) {
    this.showLabels = show;
    this._drawLabels(0);
  }

  _fill(d) {
    if (d.is_target) return "var(--target)";
    if (this.colorMode === "confidence") return this.confidenceScale(d.blackbox_proba_bad);
    if (this.colorMode === "deviation") {
      return d.surrogate_pred !== d.blackbox_pred ? "var(--deviation)" : "var(--agree)";
    }
    return d.blackbox_pred === "bad" ? "var(--bad)" : "var(--good)";
  }

  render(points, opts = {}) {
    this.points = points;
    const { width, height } = this._size();
    this.svg.attr("viewBox", `0 0 ${width} ${height}`);
    const dur = opts.instant ? 0 : SCATTER_TRANSITION_MS;

    const xExtent = d3.extent(points, (d) => d.x);
    const yExtent = d3.extent(points, (d) => d.y);
    const padX = (xExtent[1] - xExtent[0] || 1) * 0.1;
    const padY = (yExtent[1] - yExtent[0] || 1) * 0.1;

    this.xScale = d3.scaleLinear().domain([xExtent[0] - padX, xExtent[1] + padX]).range([40, width - 20]);
    this.yScale = d3.scaleLinear().domain([yExtent[0] - padY, yExtent[1] + padY]).range([height - 30, 20]);

    this.brushLayer.call(this.brush.extent([[0, 0], [width, height]]));

    const sel = this.pointsLayer.selectAll("circle.point").data(points, (d) => d.index);
    sel.exit().transition().duration(dur).attr("r", 0).remove();

    const entered = sel.enter().append("circle")
      .attr("class", "point")
      .attr("cx", (d) => this.xScale(d.x))
      .attr("cy", (d) => this.yScale(d.y))
      .attr("r", 0);

    const merged = entered.merge(sel)
      .attr("class", "point")
      .classed("target", (d) => d.is_target)
      .on("mousemove", (event, d) => this._showTooltip(event, d))
      .on("mouseleave", () => this.tooltip.classed("hidden", true))
      .on("click", (event, d) => {
        if (this.onSelectIndices) this.onSelectIndices([d.index]);
      });
    merged.transition().duration(dur)
      .attr("cx", (d) => this.xScale(d.x))
      .attr("cy", (d) => this.yScale(d.y))
      .attr("r", (d) => (d.is_target ? 7 : 4))
      .attr("fill", (d) => this._fill(d));
    // keep the target on top
    this.pointsLayer.selectAll("circle.point").filter((d) => d.is_target).raise();

    this._drawLabels(dur);
    this.clearHighlight();
  }

  _restyle() {
    this.pointsLayer.selectAll("circle.point")
      .transition().duration(300)
      .attr("fill", (d) => this._fill(d));
  }

  _drawLabels(dur) {
    const data = this.showLabels ? this.points : [];
    const sel = this.labelsLayer.selectAll("text.point-label").data(data, (d) => d.index);
    sel.exit().remove();
    sel.enter().append("text").attr("class", "point-label")
      .attr("x", (d) => this.xScale(d.x) + 6)
      .attr("y", (d) => this.yScale(d.y) - 5)
      .merge(sel)
      .classed("target-label", (d) => d.is_target)
      .text((d) => (d.is_target ? "target" : d.index))
      .transition().duration(dur)
      .attr("x", (d) => this.xScale(d.x) + 6)
      .attr("y", (d) => this.yScale(d.y) - 5);
  }

  _showTooltip(event, d) {
    const feats = Object.entries(d.features).slice(0, 6)
      .map(([k, v]) => `${k}: ${typeof v === "number" ? v.toFixed(1) : v}`)
      .join("<br/>");
    const conf = (d.blackbox_confidence * 100).toFixed(0);
    const deviates = d.surrogate_pred !== d.blackbox_pred;
    this.tooltip
      .classed("hidden", false)
      .style("left", (event.offsetX + 16) + "px")
      .style("top", (event.offsetY + 8) + "px")
      .html(`<b>${d.is_target ? "TARGET" : "instance " + d.index}</b><br/>
             black-box: <b>${d.blackbox_pred}</b> (${conf}% confidence) / surrogate: <b>${d.surrogate_pred}</b>
             ${deviates ? '<br/><span class="warn">surrogate deviates from black-box</span>' : ""}<br/>${feats}`);
  }

  _onBrush(event) {
    if (!event.selection) return;
    const [[x0, y0], [x1, y1]] = event.selection;
    const selected = this.points.filter((d) => {
      const px = this.xScale(d.x), py = this.yScale(d.y);
      return px >= x0 && px <= x1 && py >= y0 && py <= y1;
    });
    if (event.type === "end") {
      if (this.onSelectIndices) this.onSelectIndices(selected.map((d) => d.index));
    }
  }

  highlightIndices(indexSet) {
    this.pointsLayer.selectAll("circle.point")
      .classed("dim", (d) => indexSet.size > 0 && !indexSet.has(d.index))
      .classed("highlighted", (d) => indexSet.has(d.index));
    this.labelsLayer.selectAll("text.point-label")
      .classed("dim", (d) => indexSet.size > 0 && !indexSet.has(d.index));
  }

  clearHighlight() {
    this.highlightIndices(new Set());
  }
}

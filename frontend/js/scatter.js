class ScatterView {
  constructor(svgId, tooltipId) {
    this.svg = d3.select(svgId);
    this.tooltip = d3.select(tooltipId);
    this.onSelectIndices = null; // callback(indices[])
    this.points = [];
    this.g = this.svg.append("g");
    this.pointsLayer = this.g.append("g").attr("class", "points-layer");

    this.zoom = d3.zoom().scaleExtent([0.3, 20]).on("zoom", (event) => {
      this.g.attr("transform", event.transform);
    });
    this.svg.call(this.zoom);

    this.brush = d3.brush().on("start brush end", (event) => this._onBrush(event));
    this.brushLayer = this.svg.append("g").attr("class", "brush-layer");
  }

  _size() {
    const node = this.svg.node();
    const rect = node.getBoundingClientRect();
    return { width: rect.width || 400, height: rect.height || 300 };
  }

  render(points) {
    this.points = points;
    const { width, height } = this._size();
    this.svg.attr("viewBox", `0 0 ${width} ${height}`);

    const xExtent = d3.extent(points, (d) => d.x);
    const yExtent = d3.extent(points, (d) => d.y);
    const padX = (xExtent[1] - xExtent[0] || 1) * 0.1;
    const padY = (yExtent[1] - yExtent[0] || 1) * 0.1;

    this.xScale = d3.scaleLinear().domain([xExtent[0] - padX, xExtent[1] + padX]).range([40, width - 20]);
    this.yScale = d3.scaleLinear().domain([yExtent[0] - padY, yExtent[1] + padY]).range([height - 30, 20]);

    this.brushLayer.call(this.brush.extent([[0, 0], [width, height]]));

    const sel = this.pointsLayer.selectAll("circle.point").data(points, (d) => d.index);
    sel.exit().remove();

    const entered = sel.enter().append("circle")
      .attr("class", "point")
      .attr("r", (d) => (d.is_target ? 7 : 4));

    entered.merge(sel)
      .attr("cx", (d) => this.xScale(d.x))
      .attr("cy", (d) => this.yScale(d.y))
      .attr("r", (d) => (d.is_target ? 7 : 4))
      .attr("fill", (d) => (d.is_target ? "var(--target)" : d.blackbox_pred === "bad" ? "var(--bad)" : "var(--good)"))
      .attr("class", "point")
      .on("mousemove", (event, d) => this._showTooltip(event, d))
      .on("mouseleave", () => this.tooltip.classed("hidden", true))
      .on("click", (event, d) => {
        if (this.onSelectIndices) this.onSelectIndices([d.index]);
      });

    this.clearHighlight();
  }

  _showTooltip(event, d) {
    const feats = Object.entries(d.features).slice(0, 6)
      .map(([k, v]) => `${k}: ${typeof v === "number" ? v.toFixed(1) : v}`)
      .join("<br/>");
    this.tooltip
      .classed("hidden", false)
      .style("left", (event.offsetX + 16) + "px")
      .style("top", (event.offsetY + 8) + "px")
      .html(`<b>${d.is_target ? "TARGET" : "instance " + d.index}</b><br/>
             black-box: <b>${d.blackbox_pred}</b> / surrogate: <b>${d.surrogate_pred}</b><br/>${feats}`);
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
  }

  clearHighlight() {
    this.pointsLayer.selectAll("circle.point").classed("dim", false).classed("highlighted", false);
  }
}

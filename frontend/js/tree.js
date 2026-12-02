// Decision Tree View (DTV)
//  - three layouts: vertical (orthogonal), radial, horizontal
//  - internal nodes labeled by feature and split value; branch labels yes/no
//  - click a node: highlight its instances in the scatter (bidirectional linking)
//  - click the +/- badge (or double click the node): collapse/expand its subtree
//  - animated transitions between layouts, collapse states and explanations
//  - node color modes: prediction, feature importance, instance count
//  - labels can be toggled on/off
const TREE_TRANSITION_MS = 600;

class TreeView {
  constructor(svgId, tooltipId, opts = {}) {
    this.svg = d3.select(svgId);
    this.tooltip = d3.select(tooltipId);
    this.g = this.svg.append("g").attr("class", "tree-root");
    this.linksLayer = this.g.append("g").attr("class", "links-layer");
    this.edgeLabelLayer = this.g.append("g").attr("class", "edge-label-layer");
    this.nodesLayer = this.g.append("g").attr("class", "nodes-layer");
    this.layout = "vertical";
    this.colorMode = "prediction"; // prediction | importance | count
    this.showLabels = true;
    this.interactive = opts.interactive !== false;
    this.onNodeClick = null; // callback(node.data)
    this.treeData = null;
    this.collapsed = new Set();
    this.prevPos = new Map(); // node id -> {px, py} from the previous render
    this.highlightSet = new Set();

    this.zoom = d3.zoom().scaleExtent([0.3, 6]).on("zoom", (event) => {
      this.g.attr("transform", event.transform);
    });
    this.svg.call(this.zoom).on("dblclick.zoom", null);
  }

  setLayout(layout) {
    this.layout = layout;
    if (this.treeData) this._update();
  }

  setColorMode(mode) {
    this.colorMode = mode;
    if (this.treeData) this._update();
  }

  setShowLabels(show) {
    this.showLabels = show;
    if (this.treeData) this._update();
  }

  expandAll() {
    this.collapsed.clear();
    if (this.treeData) this._update();
  }

  toggleCollapse(nodeId) {
    if (this.collapsed.has(nodeId)) this.collapsed.delete(nodeId);
    else this.collapsed.add(nodeId);
    this._update();
  }

  _size() {
    const rect = this.svg.node().getBoundingClientRect();
    return { width: rect.width || 400, height: rect.height || 300 };
  }

  // Public entry point. A new tree resets collapse state unless asked not to.
  render(treeJson, opts = {}) {
    const isNewTree = treeJson !== this.treeData;
    this.treeData = treeJson;
    if (isNewTree && !opts.keepCollapsed) this.collapsed.clear();
    if (!opts.keepHighlight) this.highlightSet = new Set();
    this._maxCount = treeJson.n_samples;
    this._maxImportance = 0;
    this._walk(treeJson, (n) => {
      if (!n.is_leaf) this._maxImportance = Math.max(this._maxImportance, n.feature_importance || 0);
    });
    this._update(opts.instant);
  }

  _walk(n, fn) {
    fn(n);
    (n.children || []).forEach((c) => this._walk(c, fn));
  }

  _countLeaves(n) {
    if (!n.children || !n.children.length) return 1;
    return n.children.reduce((s, c) => s + this._countLeaves(c), 0);
  }

  _update(instant) {
    const { width, height } = this._size();
    this.svg.attr("viewBox", `0 0 ${width} ${height}`);
    const collapsed = this.collapsed;
    const root = d3.hierarchy(this.treeData, (d) =>
      d.children && d.children.length && !collapsed.has(d.id) ? d.children : null
    );

    let linkPath;
    if (this.layout === "vertical") {
      d3.tree().size([width - 80, height - 100])(root);
      root.each((d) => { d.px = d.x + 40; d.py = d.y + 45; });
      linkPath = this._orthoVertical;
    } else if (this.layout === "horizontal") {
      d3.tree().size([height - 60, width - 200])(root);
      root.each((d) => { d.px = d.y + 70; d.py = d.x + 30; });
      linkPath = this._orthoHorizontal;
    } else {
      const radius = Math.min(width, height) / 2 - 70;
      d3.tree().size([2 * Math.PI, radius])
        .separation((a, b) => (a.parent === b.parent ? 1 : 2) / (a.depth || 1))(root);
      root.each((d) => {
        const angle = d.x - Math.PI / 2;
        d.px = width / 2 + d.y * Math.cos(angle);
        d.py = height / 2 + d.y * Math.sin(angle);
      });
      linkPath = (l) => `M${l.source.px},${l.source.py} L${l.target.px},${l.target.py}`;
    }

    const nodes = root.descendants();
    const links = root.links();
    const posById = new Map(nodes.map((d) => [d.data.id, d]));
    const dur = instant ? 0 : TREE_TRANSITION_MS;

    // where an entering/exiting element should grow from / shrink to:
    // the nearest visible ancestor in the new layout, else the old position
    const anchorFor = (id, ancestorIds) => {
      for (let i = ancestorIds.length - 1; i >= 0; i--) {
        const a = posById.get(ancestorIds[i]);
        if (a) return { px: a.px, py: a.py };
      }
      const p = this.prevPos.get(id);
      return p || { px: width / 2, py: 40 };
    };
    const ancestorsOf = (d) => d.ancestors().slice(1).reverse().map((a) => a.data.id);

    // ---- links ----
    const linkSel = this.linksLayer.selectAll("path.tree-link").data(links, (d) => d.target.data.id);
    const prev = this.prevPos;
    linkSel.exit().each(function () {
      const el = d3.select(this);
      const t = el.datum().target.data.id;
      const a = posById.get(el.datum().source.data.id) || prev.get(t) || { px: width / 2, py: 40 };
      el.transition().duration(dur)
        .attr("d", `M${a.px},${a.py} L${a.px},${a.py}`).style("opacity", 0).remove();
    });
    const linkEnter = linkSel.enter().append("path").attr("class", "tree-link")
      .attr("d", (d) => {
        const p = this.prevPos.get(d.source.data.id) || { px: d.source.px, py: d.source.py };
        return `M${p.px},${p.py} L${p.px},${p.py}`;
      })
      .style("opacity", 0);
    linkEnter.merge(linkSel)
      .classed("highlighted", (d) => this.highlightSet.has(d.source.data.id) && this.highlightSet.has(d.target.data.id))
      .transition().duration(dur)
      .attr("d", linkPath)
      .style("opacity", 1);

    // ---- branch (edge) labels: yes / no ----
    const edgeLabels = this.showLabels ? links : [];
    const edgeSel = this.edgeLabelLayer.selectAll("text.edge-label").data(edgeLabels, (d) => d.target.data.id);
    edgeSel.exit().remove();
    edgeSel.enter().append("text").attr("class", "edge-label").attr("text-anchor", "middle")
      .attr("x", (d) => d.source.px).attr("y", (d) => d.source.py).style("opacity", 0)
      .merge(edgeSel)
      .text((d) => this._branchLabel(d.source.data, d.target.data))
      .transition().duration(dur)
      .attr("x", (d) => this._edgeLabelPos(d).x)
      .attr("y", (d) => this._edgeLabelPos(d).y)
      .style("opacity", 1);

    // ---- nodes ----
    const nodeSel = this.nodesLayer.selectAll("g.tree-node").data(nodes, (d) => d.data.id);
    nodeSel.exit().each(function (d) {
      const a = anchorFor(d.data.id, ancestorsOf(d));
      d3.select(this).transition().duration(dur)
        .attr("transform", `translate(${a.px},${a.py})`).style("opacity", 0).remove();
    });

    const entered = nodeSel.enter().append("g").attr("class", "tree-node")
      .attr("transform", (d) => {
        const a = anchorFor(d.data.id, ancestorsOf(d));
        return `translate(${a.px},${a.py})`;
      })
      .style("opacity", 0);
    entered.append("circle").attr("class", "node-circle");
    entered.append("text").attr("class", "node-label l1").attr("text-anchor", "middle");
    entered.append("text").attr("class", "node-label l2").attr("text-anchor", "middle");
    const badge = entered.append("g").attr("class", "collapse-badge");
    badge.append("circle").attr("r", 5.5);
    badge.append("text").attr("text-anchor", "middle").attr("dy", "0.33em");
    entered.append("text").attr("class", "hidden-count").attr("text-anchor", "start");

    const merged = entered.merge(nodeSel);
    merged.transition().duration(dur)
      .attr("transform", (d) => `translate(${d.px},${d.py})`)
      .style("opacity", 1);

    merged.select("circle.node-circle")
      .classed("highlighted", (d) => this.highlightSet.has(d.data.id))
      .classed("collapsed", (d) => this.collapsed.has(d.data.id))
      .attr("r", (d) => this._radius(d.data))
      .attr("fill", (d) => this._nodeColor(d.data))
      .style("stroke", (d) => this._nodeStroke(d.data))
      .style("stroke-width", (d) => (this._nodeStroke(d.data) ? "3px" : null))
      .on("mousemove", (event, d) => this._showTooltip(event, d.data))
      .on("mouseleave", () => this.tooltip.classed("hidden", true))
      .on("click", (event, d) => {
        if (this.interactive && this.onNodeClick) this.onNodeClick(d.data);
      })
      .on("dblclick", (event, d) => {
        event.stopPropagation();
        if (this.interactive && !d.data.is_leaf) this.toggleCollapse(d.data.id);
      });

    // labels: internal = feature + split value, leaf = prediction + count
    const labelOffset = (d) => -(this._radius(d.data) + 14);
    merged.select("text.l1")
      .attr("dy", labelOffset)
      .style("display", this.showLabels ? null : "none")
      .text((d) => (d.data.is_leaf ? d.data.prediction : d.data.base_feature || d.data.feature));
    merged.select("text.l2")
      .attr("dy", (d) => labelOffset(d) + 11)
      .style("display", this.showLabels ? null : "none")
      .text((d) => (d.data.is_leaf ? `n=${d.data.n_samples}` : this._splitText(d.data)));

    merged.select("g.collapse-badge")
      .style("display", (d) => (d.data.is_leaf || !this.interactive ? "none" : null))
      .attr("transform", (d) => `translate(${this._radius(d.data) + 6},${this._radius(d.data) + 2})`)
      .on("click", (event, d) => {
        event.stopPropagation();
        this.toggleCollapse(d.data.id);
      })
      .select("text")
      .text((d) => (this.collapsed.has(d.data.id) ? "+" : "−"));

    merged.select("text.hidden-count")
      .attr("dx", (d) => this._radius(d.data) + 14)
      .attr("dy", (d) => this._radius(d.data) + 5)
      .text((d) => (this.collapsed.has(d.data.id) ? `${this._countLeaves(d.data)} leaves hidden` : ""));

    // remember positions for the next transition
    this.prevPos = new Map(nodes.map((d) => [d.data.id, { px: d.px, py: d.py }]));
    this._renderLegend();
  }

  _orthoVertical(l) {
    const midY = (l.source.py + l.target.py) / 2;
    return `M${l.source.px},${l.source.py} V${midY} H${l.target.px} V${l.target.py}`;
  }

  _orthoHorizontal(l) {
    const midX = (l.source.px + l.target.px) / 2;
    return `M${l.source.px},${l.source.py} H${midX} V${l.target.py} H${l.target.px}`;
  }

  _fmt(v) {
    return Math.abs(v) >= 100 ? v.toFixed(0) : (+v.toPrecision(3)).toString();
  }

  // node shows the split value; the branches carry the condition
  _splitText(d) {
    if (d.split_kind === "categorical") return `split on: ${d.category}`;
    return `split at: ${this._fmt(d.threshold)}`;
  }

  // branch label = the condition that holds on that branch, e.g. "= yes" or "> 1.29"
  _branchLabel(parent, child) {
    const isLeft = parent.children && parent.children[0] && parent.children[0].id === child.id;
    if (parent.edge_left) return isLeft ? parent.edge_left : parent.edge_right;
    return isLeft ? `≤ ${this._fmt(parent.threshold)}` : `> ${this._fmt(parent.threshold)}`;
  }

  _edgeLabelPos(l) {
    if (this.layout === "vertical") {
      return { x: l.target.px, y: (l.source.py + l.target.py) / 2 + 12 };
    }
    if (this.layout === "horizontal") {
      return { x: (l.source.px + l.target.px) / 2 + 14, y: l.target.py - 4 };
    }
    return { x: (l.source.px + l.target.px) / 2, y: (l.source.py + l.target.py) / 2 };
  }

  _radius(d) {
    if (this.colorMode === "count") {
      return 5 + 7 * Math.sqrt(d.n_samples / (this._maxCount || 1));
    }
    return d.is_leaf ? 9 : 7;
  }

  _nodeColor(d) {
    if (this.colorMode === "count") {
      return d3.interpolateGnBu(0.25 + 0.75 * (d.n_samples / (this._maxCount || 1)));
    }
    if (d.is_leaf) {
      return d.prediction === "bad" ? "var(--bad)" : "var(--good)";
    }
    if (this.colorMode === "importance") {
      const t = (d.feature_importance || 0) / (this._maxImportance || 1);
      return d3.interpolatePurples(0.2 + 0.8 * t);
    }
    return "var(--internal-node)";
  }

  _nodeStroke(d) {
    // in count mode the fill encodes size, so leaves keep their class as a ring
    if (this.colorMode === "count" && d.is_leaf) {
      return d.prediction === "bad" ? "var(--bad)" : "var(--good)";
    }
    return null;
  }

  _renderLegend() {
    const container = this.svg.node().parentNode.querySelector(".tree-legend");
    if (!container) return;
    const sel = d3.select(container);
    if (this.colorMode === "importance") {
      sel.html(`<span class="grad grad-imp"></span> internal node: split-feature importance (low to high) &middot; leaves: predicted class`);
    } else if (this.colorMode === "count") {
      sel.html(`<span class="grad grad-count"></span> node size and color: instance count (low to high) &middot; leaf ring: predicted class`);
    } else {
      sel.html(`<i class="dot good"></i> good leaf <i class="dot bad"></i> bad leaf &middot; branch labels give the condition on that branch &middot; click a node to link, &plusmn; or double click to collapse`);
    }
  }

  _showTooltip(event, d) {
    const lines = [];
    if (!d.is_leaf) {
      if (d.split_kind === "categorical") {
        lines.push(`split: <b>${d.base_feature}</b> = ${d.category}?`);
      } else {
        lines.push(`split: <b>${d.feature}</b> &le; ${d.threshold.toFixed(3)}`);
      }
      lines.push(`feature importance: ${(d.feature_importance * 100).toFixed(1)}%`);
    } else {
      lines.push(`leaf prediction: <b>${d.prediction}</b>`);
    }
    lines.push(`samples: ${d.n_samples}`);
    const counts = Object.entries(d.class_counts).map(([k, v]) => `${k}: ${v}`).join(", ");
    lines.push(counts);
    if (this.collapsed.has(d.id)) lines.push(`<i>collapsed (${this._countLeaves(d)} leaves hidden)</i>`);
    this.tooltip
      .classed("hidden", false)
      .style("left", (event.offsetX + 16) + "px")
      .style("top", (event.offsetY + 8) + "px")
      .html(lines.join("<br/>"));
  }

  highlightPath(nodeIdSet) {
    this.highlightSet = nodeIdSet;
    this.nodesLayer.selectAll("g.tree-node circle.node-circle")
      .classed("highlighted", (d) => nodeIdSet.has(d.data.id));
    this.linksLayer.selectAll("path.tree-link")
      .classed("highlighted", (d) => nodeIdSet.has(d.source.data.id) && nodeIdSet.has(d.target.data.id));
  }

  clearHighlight() {
    this.highlightPath(new Set());
  }

  findNode(nodeId) {
    if (!this.treeData) return null;
    let found = null;
    this._walk(this.treeData, (n) => { if (n.id === nodeId) found = n; });
    return found;
  }
}

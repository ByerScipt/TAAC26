(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';

  const CFG = {
    COL_GAP: 26,
    RANK_GAP: 28,
    PAD_X: 24,
    PAD_TOP: 18,
    PAD_BOT: 18,
    HEADER_H: 26,
    LANE_W: 20,
    CORNER_R: 7,
    IO_STUB: 22,
    ROOT_PAD: 38
  };

  function estimateTextWidth(text, fontSize) {
    if (!text) return 0;
    let units = 0;
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i);
      if (code > 255) {
        units += 1.04;
      } else if ('ilIj1.,:|! '.indexOf(text[i]) >= 0) {
        units += 0.36;
      } else if ('mwMW@QG'.indexOf(text[i]) >= 0) {
        units += 0.85;
      } else if (code >= 65 && code <= 90) {
        units += 0.7;
      } else {
        units += 0.55;
      }
    }
    return Math.ceil(units * fontSize);
  }

  function defaultActiveMods(data) {
    const set = new Set();
    for (const m of (data && data.mods) || []) {
      if (m.defaultOn !== false) set.add(m.id);
    }
    return set;
  }

  function resolveNodeDef(nodeId, nodes, activeMods) {
    const def = nodes && nodes[nodeId];
    if (!def) return null;
    if (def.mod && activeMods && !activeMods.has(def.mod)) {
      if (def.baseline) {
        return {
          ...def,
          ...def.baseline,
          _isCustomActive: false,
          _isGhosted: false,
          _modActive: false
        };
      }
      return {
        ...def,
        _isCustomActive: false,
        _isGhosted: true,
        _modActive: false
      };
    }
    return {
      ...def,
      _isCustomActive: def.origin === 'custom',
      _isGhosted: false,
      _modActive: true
    };
  }

  function isExpanded(nodeId, nodes, expandedSet, activeMods) {
    const def = resolveNodeDef(nodeId, nodes, activeMods);
    return Boolean(def && def.expandable && Array.isArray(def.ranks) && def.ranks.length > 0 && expandedSet.has(nodeId));
  }

  function collectParentMap(data, activeMods) {
    const mods = activeMods || defaultActiveMods(data);
    const parentOf = {};
    const walk = (ranks, parentId) => {
      if (!Array.isArray(ranks)) return;
      for (const row of ranks) {
        for (const id of row) {
          parentOf[id] = parentId;
          const node = resolveNodeDef(id, data.nodes, mods);
          if (node && Array.isArray(node.ranks)) {
            walk(node.ranks, id);
          }
        }
      }
    };
    if (data && data.root && Array.isArray(data.root.ranks)) {
      walk(data.root.ranks, null);
    }
    return parentOf;
  }

  function buildRankLookup(ranks) {
    const rankOf = {};
    const colOf = {};
    for (let r = 0; r < (ranks || []).length; r++) {
      for (let c = 0; c < ranks[r].length; c++) {
        rankOf[ranks[r][c]] = r;
        colOf[ranks[r][c]] = c;
      }
    }
    return { rankOf, colOf };
  }

  function countSkipLanes(ranks, edges) {
    const { rankOf } = buildRankLookup(ranks);
    let left = 0;
    let right = 0;
    for (const e of edges || []) {
      const r1 = rankOf[e.from];
      const r2 = rankOf[e.to];
      const isCross = e.kind === 'skip' || (r1 !== undefined && r2 !== undefined && r2 - r1 > 1);
      if (isCross) {
        if (e.side === 'left') left += 1;
        else right += 1;
      }
    }
    return { left, right };
  }

  function measureLeaf(nodeDef) {
    const shape = nodeDef.shape || 'rect';
    const label = nodeDef.label || '';
    const params = nodeDef.params || '';
    if (shape === 'circle') {
      const r = label.length >= 3 ? 15 : 13;
      return { w: r * 2, h: r * 2 };
    }
    if (shape === 'math-qk') {
      return { w: 108, h: 46 };
    }
    if (shape.startsWith('plot-')) {
      const lw = estimateTextWidth(label, 11.5);
      return { w: Math.max(94, lw + 56), h: 36 };
    }
    if (shape === 'trapezoid-up' || shape === 'trapezoid-down') {
      const w = Math.max(134, estimateTextWidth(label, 11.5) + 46, estimateTextWidth(params, 9.5) + 46);
      return { w: Math.min(206, w), h: 44 };
    }
    const labelW = estimateTextWidth(label, 11.5);
    const paramsW = estimateTextWidth(params, 9.5);
    const minW = nodeDef.expandable ? 128 : 108;
    const pad = nodeDef.expandable ? 36 : 26;
    const w = Math.min(210, Math.max(minW, labelW + pad, paramsW + pad));
    const h = params ? 42 : 32;
    return { w, h };
  }

  function measureContainer(containerId, ranks, edges, nodes, expandedSet, activeMods, cache, isRoot) {
    const measuredRanks = [];
    let maxRankW = 0;
    let totalRanksH = 0;

    for (let r = 0; r < ranks.length; r++) {
      const row = ranks[r];
      const rowItems = [];
      let rowW = 0;
      let rowH = 0;
      for (let c = 0; c < row.length; c++) {
        const cid = row[c];
        const cMeasure = measureNode(cid, nodes, expandedSet, activeMods, cache);
        rowItems.push({ id: cid, ...cMeasure });
        rowW += cMeasure.w;
        if (c > 0) rowW += CFG.COL_GAP;
        if (cMeasure.h > rowH) rowH = cMeasure.h;
      }
      measuredRanks.push({ items: rowItems, w: rowW, h: rowH });
      if (rowW > maxRankW) maxRankW = rowW;
      totalRanksH += rowH;
      if (r > 0) totalRanksH += CFG.RANK_GAP;
    }

    const lanes = countSkipLanes(ranks, edges);
    const symGutter = Math.max(lanes.left, lanes.right) * CFG.LANE_W;

    let titleW = 0;
    if (!isRoot) {
      const def = resolveNodeDef(containerId, nodes, activeMods);
      if (def) {
        const toggleExtra = def.mod && def.modToggle ? 22 : 0;
        titleW = estimateTextWidth(def.label || '', 11.5) + estimateTextWidth(def.params || '', 9.5) + 46 + toggleExtra;
      }
    }

    const innerW = Math.max(maxRankW, titleW, 112);
    const w = innerW + 2 * CFG.PAD_X + 2 * symGutter;
    const headerH = isRoot ? 0 : CFG.HEADER_H;
    const h = headerH + CFG.PAD_TOP + totalRanksH + CFG.PAD_BOT;

    return {
      w,
      h,
      innerW,
      gutter: symGutter,
      leftLanes: lanes.left,
      rightLanes: lanes.right,
      headerH,
      measuredRanks
    };
  }

  function measureNode(nodeId, nodes, expandedSet, activeMods, cache) {
    if (cache[nodeId]) return cache[nodeId];
    const def = resolveNodeDef(nodeId, nodes, activeMods);
    if (!def) {
      const fallback = { w: 112, h: 32, expanded: false };
      cache[nodeId] = fallback;
      return fallback;
    }
    if (isExpanded(nodeId, nodes, expandedSet, activeMods)) {
      const m = measureContainer(nodeId, def.ranks, def.edges || [], nodes, expandedSet, activeMods, cache, false);
      const res = { ...m, expanded: true };
      cache[nodeId] = res;
      return res;
    }
    const leaf = measureLeaf(def);
    const res = { ...leaf, expanded: false };
    cache[nodeId] = res;
    return res;
  }

  function roundedOrthPath(points, radius) {
    if (!points || points.length < 2) return '';
    if (points.length === 2) {
      return `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)} L ${points[1].x.toFixed(2)} ${points[1].y.toFixed(2)}`;
    }
    const d = [`M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`];
    for (let i = 1; i < points.length - 1; i++) {
      const p0 = points[i - 1];
      const p1 = points[i];
      const p2 = points[i + 1];
      const dx1 = p1.x - p0.x;
      const dy1 = p1.y - p0.y;
      const dx2 = p2.x - p1.x;
      const dy2 = p2.y - p1.y;
      const len1 = Math.hypot(dx1, dy1);
      const len2 = Math.hypot(dx2, dy2);
      if (len1 < 1e-3 || len2 < 1e-3) {
        d.push(`L ${p1.x.toFixed(2)} ${p1.y.toFixed(2)}`);
        continue;
      }
      const r = Math.min(radius, len1 / 2, len2 / 2);
      const ux1 = dx1 / len1;
      const uy1 = dy1 / len1;
      const ux2 = dx2 / len2;
      const uy2 = dy2 / len2;
      const ax = p1.x - ux1 * r;
      const ay = p1.y - uy1 * r;
      const bx = p1.x + ux2 * r;
      const by = p1.y + uy2 * r;
      d.push(`L ${ax.toFixed(2)} ${ay.toFixed(2)}`);
      d.push(`Q ${p1.x.toFixed(2)} ${p1.y.toFixed(2)} ${bx.toFixed(2)} ${by.toFixed(2)}`);
    }
    const last = points[points.length - 1];
    d.push(`L ${last.x.toFixed(2)} ${last.y.toFixed(2)}`);
    return d.join(' ');
  }

  function roundedPolygonPath(points, radius) {
    const n = points.length;
    const cmds = [];
    for (let i = 0; i < n; i++) {
      const prev = points[(i - 1 + n) % n];
      const curr = points[i];
      const next = points[(i + 1) % n];
      const dx1 = curr.x - prev.x;
      const dy1 = curr.y - prev.y;
      const dx2 = next.x - curr.x;
      const dy2 = next.y - curr.y;
      const len1 = Math.hypot(dx1, dy1);
      const len2 = Math.hypot(dx2, dy2);
      const r = Math.min(radius, len1 / 3, len2 / 3);
      const ax = curr.x - (dx1 / len1) * r;
      const ay = curr.y - (dy1 / len1) * r;
      const bx = curr.x + (dx2 / len2) * r;
      const by = curr.y + (dy2 / len2) * r;
      cmds.push(i === 0 ? `M ${ax.toFixed(2)} ${ay.toFixed(2)}` : `L ${ax.toFixed(2)} ${ay.toFixed(2)}`);
      cmds.push(`Q ${curr.x.toFixed(2)} ${curr.y.toFixed(2)} ${bx.toFixed(2)} ${by.toFixed(2)}`);
    }
    cmds.push('Z');
    return cmds.join(' ');
  }

  function pointsToSegments(points) {
    const segs = [];
    for (let i = 0; i < points.length - 1; i++) {
      const a = points[i];
      const b = points[i + 1];
      if (Math.hypot(b.x - a.x, b.y - a.y) > 0.2) {
        segs.push([a.x, a.y, b.x, b.y]);
      }
    }
    return segs;
  }

  function layoutDiagram(data, expandedSet, activeModsInput) {
    const nodes = (data && data.nodes) || {};
    const root = (data && data.root) || { ranks: [], edges: [] };
    const activeMods = activeModsInput || defaultActiveMods(data);
    const cache = {};
    const rootMeasure = measureContainer(
      'root',
      root.ranks || [],
      root.edges || [],
      nodes,
      expandedSet,
      activeMods,
      cache,
      true
    );

    const boxes = {};
    const placedNodes = [];
    const placedGroups = [];
    const placedEdges = [];
    const siblingGroups = [];

    const hasTopIO = Boolean(data && data.io && data.io.top);
    const hasBotIO = Boolean(data && data.io && data.io.bottom);
    const topOffset = CFG.ROOT_PAD + (hasTopIO ? CFG.IO_STUB + 18 : 0);
    const rootX = CFG.ROOT_PAD;
    const rootY = topOffset;

    function pushEdge(kind, points, arrow, containerId, fromId, toId, dots) {
      placedEdges.push({
        kind,
        d: roundedOrthPath(points, CFG.CORNER_R),
        arrow,
        segments: pointsToSegments(points),
        containerId,
        fromId: fromId || null,
        toId: toId || null,
        dots: dots || []
      });
    }

    function emitBusFanOut(srcX, srcY, targets, yBus, arrow, containerId, fromId) {
      if (targets.length === 0) return;
      if (targets.length === 1) {
        const t = targets[0];
        const pts = Math.abs(srcX - t.x) < 0.8
          ? [{ x: srcX, y: srcY }, { x: srcX, y: t.y }]
          : [{ x: srcX, y: srcY }, { x: srcX, y: yBus }, { x: t.x, y: yBus }, { x: t.x, y: t.y }];
        pushEdge('data', pts, arrow, containerId, fromId, t.id, []);
        return;
      }
      const xs = targets.map((t) => t.x).concat([srcX]);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const dots = [];
      if (srcX > minX + 1 && srcX < maxX - 1) {
        dots.push({ x: srcX, y: yBus });
      }
      pushEdge('data', [{ x: srcX, y: srcY }, { x: srcX, y: yBus }], false, containerId, fromId, null, dots);
      if (maxX - minX > 0.8) {
        pushEdge('data', [{ x: minX, y: yBus }, { x: maxX, y: yBus }], false, containerId, fromId, null, []);
      }
      for (const t of targets) {
        pushEdge('data', [{ x: t.x, y: yBus }, { x: t.x, y: t.y }], arrow, containerId, fromId, t.id, []);
      }
    }

    function emitBusFanIn(sources, tgtX, tgtY, yBus, arrow, containerId, toId) {
      if (sources.length === 0) return;
      if (sources.length === 1) {
        const s = sources[0];
        const pts = Math.abs(s.x - tgtX) < 0.8
          ? [{ x: tgtX, y: s.y }, { x: tgtX, y: tgtY }]
          : [{ x: s.x, y: s.y }, { x: s.x, y: yBus }, { x: tgtX, y: yBus }, { x: tgtX, y: tgtY }];
        pushEdge('data', pts, arrow, containerId, s.id, toId, []);
        return;
      }
      const xs = sources.map((s) => s.x).concat([tgtX]);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const dots = [];
      if (tgtX > minX + 1 && tgtX < maxX - 1) {
        dots.push({ x: tgtX, y: yBus });
      }
      for (const s of sources) {
        pushEdge('data', [{ x: s.x, y: s.y }, { x: s.x, y: yBus }], false, containerId, s.id, toId, []);
      }
      if (maxX - minX > 0.8) {
        pushEdge('data', [{ x: minX, y: yBus }, { x: maxX, y: yBus }], false, containerId, null, toId, []);
      }
      pushEdge('data', [{ x: tgtX, y: yBus }, { x: tgtX, y: tgtY }], arrow, containerId, null, toId, dots);
    }

    function placeContainer(containerId, boxX, boxY, measure, ranks, edges, isRoot) {
      const contentX = boxX + CFG.PAD_X + measure.gutter;
      let curY = boxY + measure.headerH + CFG.PAD_TOP;
      const childrenIds = [];
      const rankBottoms = [];
      const rankTops = [];
      const { rankOf } = buildRankLookup(ranks);

      for (let r = 0; r < measure.measuredRanks.length; r++) {
        const rank = measure.measuredRanks[r];
        rankTops.push(curY);
        let curX = contentX + (measure.innerW - rank.w) / 2;
        for (let c = 0; c < rank.items.length; c++) {
          const item = rank.items[c];
          const cy = curY + (rank.h - item.h) / 2;
          const box = { id: item.id, x: curX, y: cy, w: item.w, h: item.h, expanded: item.expanded };
          boxes[item.id] = box;
          childrenIds.push(item.id);

          const resolvedDef = resolveNodeDef(item.id, nodes, activeMods);
          if (item.expanded) {
            placedGroups.push({ id: item.id, box, def: resolvedDef });
            placeContainer(item.id, curX, cy, item, resolvedDef.ranks || [], resolvedDef.edges || [], false);
          } else {
            placedNodes.push({ id: item.id, box, def: resolvedDef });
          }
          curX += item.w + CFG.COL_GAP;
        }
        rankBottoms.push(curY + rank.h);
        curY += rank.h + CFG.RANK_GAP;
      }

      if (childrenIds.length > 0) {
        siblingGroups.push({ parentId: isRoot ? 'root' : containerId, ids: childrenIds });
      }

      const sameRank = [];
      const skipList = [];
      const adjacentByGap = {};
      const downwardStemEndY = {};
      const incomingAdjacentCount = {};
      const outgoingAdjacentCount = {};

      for (const e of edges || []) {
        const r1 = rankOf[e.from];
        const r2 = rankOf[e.to];
        if (r1 === undefined || r2 === undefined) continue;
        if (e.kind === 'skip' || r2 - r1 > 1 || r2 < r1) {
          skipList.push(e);
        } else if (r1 === r2) {
          sameRank.push(e);
        } else {
          if (!adjacentByGap[r1]) adjacentByGap[r1] = [];
          adjacentByGap[r1].push(e);
          incomingAdjacentCount[e.to] = (incomingAdjacentCount[e.to] || 0) + 1;
          outgoingAdjacentCount[e.from] = (outgoingAdjacentCount[e.from] || 0) + 1;
        }
      }

      for (const e of sameRank) {
        const fb = boxes[e.from];
        const tb = boxes[e.to];
        if (!fb || !tb) continue;
        const goRight = fb.x < tb.x;
        const pts = [
          { x: goRight ? fb.x + fb.w : fb.x, y: fb.y + fb.h / 2 },
          { x: goRight ? tb.x : tb.x + tb.w, y: tb.y + tb.h / 2 }
        ];
        pushEdge('data', pts, true, containerId, e.from, e.to, []);
      }

      for (const rStr of Object.keys(adjacentByGap)) {
        const r = Number(rStr);
        const list = adjacentByGap[r];
        const gapTop = rankBottoms[r];
        const gapBot = rankTops[r + 1];
        const gapH = Math.max(12, gapBot - gapTop);

        const byTo = {};
        for (const e of list) {
          if (!byTo[e.to]) byTo[e.to] = [];
          byTo[e.to].push(e);
        }

        const bundles = [];
        const singleLeft = [];
        for (const [toId, group] of Object.entries(byTo)) {
          if (group.length >= 2) {
            bundles.push({ type: 'fanin', to: toId, items: group });
          } else {
            singleLeft.push(group[0]);
          }
        }
        const byFrom = {};
        for (const e of singleLeft) {
          if (!byFrom[e.from]) byFrom[e.from] = [];
          byFrom[e.from].push(e);
        }
        for (const [fromId, group] of Object.entries(byFrom)) {
          if (group.length >= 2) {
            bundles.push({ type: 'fanout', from: fromId, items: group });
          } else {
            bundles.push({ type: 'single', edge: group[0] });
          }
        }

        const multiCount = bundles.filter((b) => {
          if (b.type === 'single') {
            const fb = boxes[b.edge.from];
            const tb = boxes[b.edge.to];
            return Math.abs((fb.x + fb.w / 2) - (tb.x + tb.w / 2)) >= 0.8;
          }
          return true;
        }).length;

        let railIdx = 0;
        for (const b of bundles) {
          if (b.type === 'single') {
            const e = b.edge;
            const fb = boxes[e.from];
            const tb = boxes[e.to];
            const sx = fb.x + fb.w / 2;
            const tx = tb.x + tb.w / 2;
            const isStraight = Math.abs(sx - tx) < 0.8;
            const yBus = isStraight ? (fb.y + fb.h + tb.y) / 2 : gapTop + (gapH * (++railIdx)) / (multiCount + 1);
            downwardStemEndY[e.from] = Math.max(downwardStemEndY[e.from] || 0, yBus);
            emitBusFanOut(sx, fb.y + fb.h, [{ id: e.to, x: tx, y: tb.y }], yBus, true, containerId, e.from);
          } else if (b.type === 'fanin') {
            const yBus = gapTop + (gapH * (++railIdx)) / (multiCount + 1);
            const tb = boxes[b.to];
            const srcs = b.items.map((e) => {
              const fb = boxes[e.from];
              downwardStemEndY[e.from] = Math.max(downwardStemEndY[e.from] || 0, yBus);
              return { id: e.from, x: fb.x + fb.w / 2, y: fb.y + fb.h };
            });
            emitBusFanIn(srcs, tb.x + tb.w / 2, tb.y, yBus, true, containerId, b.to);
          } else if (b.type === 'fanout') {
            const yBus = gapTop + (gapH * (++railIdx)) / (multiCount + 1);
            const fb = boxes[b.from];
            downwardStemEndY[b.from] = Math.max(downwardStemEndY[b.from] || 0, yBus);
            const tgts = b.items.map((e) => {
              const tb = boxes[e.to];
              return { id: e.to, x: tb.x + tb.w / 2, y: tb.y };
            });
            emitBusFanOut(fb.x + fb.w / 2, fb.y + fb.h, tgts, yBus, true, containerId, b.from);
          }
        }
      }

      if (!isRoot && ranks.length > 0) {
        const entryPortX = boxX + measure.w / 2;
        const entryPortY = boxY + measure.headerH;
        const firstRank = ranks[0] || [];
        const entryTargets = firstRank.filter((id) => !incomingAdjacentCount[id]);
        const targets = entryTargets.length > 0 ? entryTargets : firstRank;
        const tgts = targets.map((tid) => {
          const tb = boxes[tid];
          return { id: tid, x: tb.x + tb.w / 2, y: tb.y };
        });
        emitBusFanOut(entryPortX, entryPortY, tgts, entryPortY + CFG.PAD_TOP * 0.55, true, containerId, containerId);

        const exitPortX = entryPortX;
        const exitPortY = boxY + measure.h;
        const lastRank = ranks[ranks.length - 1] || [];
        const exitSources = lastRank
          .filter((sid) => !outgoingAdjacentCount[sid])
          .map((sid) => {
            const sb = boxes[sid];
            downwardStemEndY[sid] = exitPortY;
            return { id: sid, x: sb.x + sb.w / 2, y: sb.y + sb.h };
          });
        emitBusFanIn(exitSources, exitPortX, exitPortY, exitPortY - CFG.PAD_BOT * 0.52, false, containerId, containerId);
      }

      let leftIdx = 0;
      let rightIdx = 0;
      const contentLeft = boxX + CFG.PAD_X + measure.gutter;
      const contentRight = boxX + measure.w - CFG.PAD_X - measure.gutter;

      for (const e of skipList) {
        const fb = boxes[e.from];
        const tb = boxes[e.to];
        if (!fb || !tb) continue;

        const isLeft = e.side === 'left';
        const idx = isLeft ? leftIdx++ : rightIdx++;
        const laneX = isLeft
          ? contentLeft - (idx + 1) * CFG.LANE_W + 4
          : contentRight + (idx + 1) * CFG.LANE_W - 4;

        const targetDef = resolveNodeDef(e.to, nodes, activeMods) || {};
        const endX = isLeft ? tb.x : tb.x + tb.w;
        const endY = targetDef.shape === 'circle'
          ? tb.y + tb.h / 2
          : (tb.expanded ? tb.y + CFG.HEADER_H / 2 : tb.y + tb.h / 2);

        const hasStem = Boolean(downwardStemEndY[e.from]);
        if (hasStem) {
          const jx = fb.x + fb.w / 2;
          const stemLen = Math.max(8, downwardStemEndY[e.from] - (fb.y + fb.h));
          const jy = fb.y + fb.h + Math.min(7 + idx * 4, stemLen - 2);
          const pts = [
            { x: jx, y: jy },
            { x: laneX, y: jy },
            { x: laneX, y: endY },
            { x: endX, y: endY }
          ];
          pushEdge('skip', pts, true, containerId, e.from, e.to, [{ x: jx, y: jy }]);
        } else {
          const sx = isLeft ? fb.x : fb.x + fb.w;
          const sy = fb.y + fb.h / 2;
          const pts = [
            { x: sx, y: sy },
            { x: laneX, y: sy },
            { x: laneX, y: endY },
            { x: endX, y: endY }
          ];
          pushEdge('skip', pts, true, containerId, e.from, e.to, []);
        }
      }
    }

    placeContainer('root', rootX, rootY, rootMeasure, root.ranks || [], root.edges || [], true);

    const ioLabels = [];
    const totalW = rootMeasure.w + CFG.ROOT_PAD * 2;
    const centerX = rootX + rootMeasure.w / 2;

    if (hasTopIO && root.ranks && root.ranks.length > 0) {
      const labelY = rootY - CFG.IO_STUB - 2;
      ioLabels.push({ x: centerX, y: labelY, text: data.io.top });
      const stubStartY = labelY + 7;
      const firstRankTgts = root.ranks[0].map((tid) => {
        const tb = boxes[tid];
        return { id: tid, x: tb.x + tb.w / 2, y: tb.y };
      });
      emitBusFanOut(centerX, stubStartY, firstRankTgts, (stubStartY + rootY + CFG.PAD_TOP) / 2, true, 'root', '__io_top__');
    }

    const totalH = rootY + rootMeasure.h + (hasBotIO ? CFG.IO_STUB + 18 : 0) + CFG.ROOT_PAD;
    if (hasBotIO && root.ranks && root.ranks.length > 0) {
      const lastRank = root.ranks[root.ranks.length - 1];
      const botLabelY = rootY + rootMeasure.h + CFG.IO_STUB + 8;
      const arrowEndY = botLabelY - 12;
      const srcs = lastRank.map((sid) => {
        const sb = boxes[sid];
        return { id: sid, x: sb.x + sb.w / 2, y: sb.y + sb.h };
      });
      emitBusFanIn(srcs, centerX, arrowEndY, (rootY + rootMeasure.h - CFG.PAD_BOT + arrowEndY) / 2, true, 'root', '__io_bot__');
      ioLabels.push({ x: centerX, y: botLabelY, text: data.io.bottom });
    }

    return {
      width: totalW,
      height: totalH,
      boxes,
      placedNodes,
      placedGroups,
      placedEdges,
      ioLabels,
      siblingGroups
    };
  }

  function createSvgHelper(createFn) {
    return function mkSvg(tag, attrs) {
      const el = createFn(SVG_NS, tag);
      if (attrs) {
        for (const [k, v] of Object.entries(attrs)) {
          el.setAttribute(k, String(v));
        }
      }
      return el;
    };
  }

  function sampleCurve(fn, xMin, xMax, yMin, yMax, steps, pw, ph) {
    const padX = 2.5;
    const padY = 2.5;
    const innerW = pw - padX * 2;
    const innerH = ph - padY * 2;
    const mapX = (x) => padX + ((x - xMin) / (xMax - xMin)) * innerW;
    const mapY = (y) => padY + ((yMax - y) / (yMax - yMin)) * innerH;

    const pts = [];
    for (let i = 0; i <= steps; i++) {
      const x = xMin + (i / steps) * (xMax - xMin);
      pts.push({ x: mapX(x), y: mapY(fn(x)) });
    }
    const lineD = pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(2)} ${p.y.toFixed(2)}`)
      .join(' ');
    const y0 = mapY(0);
    const x0 = mapX(0);
    const fillD = `${lineD} L ${pts[pts.length - 1].x.toFixed(2)} ${y0.toFixed(2)} L ${pts[0].x.toFixed(2)} ${y0.toFixed(2)} Z`;
    return { lineD, fillD, x0, y0, mapY };
  }

  function renderMiniPlotInto(mkSvg, parentG, box, kind) {
    const pw = 34;
    const ph = 22;
    const px = 7;
    const py = (box.h - ph) / 2;
    const g = mkSvg('g', { transform: `translate(${px}, ${py})` });
    g.appendChild(mkSvg('rect', { x: 0, y: 0, width: pw, height: ph, rx: 3.5, ry: 3.5, class: 'mini-box' }));

    if (kind === 'plot-softmax') {
      const baseY = ph - 3;
      g.appendChild(mkSvg('line', { x1: 2.5, y1: baseY, x2: pw - 2.5, y2: baseY, class: 'mini-axis' }));
      const probs = [0.08, 0.16, 0.52, 0.18, 0.06];
      const maxBarH = ph - 6.5;
      const barW = 3.6;
      const gap = 2.0;
      const totalBarW = probs.length * barW + (probs.length - 1) * gap;
      let bx = (pw - totalBarW) / 2;
      for (let i = 0; i < probs.length; i++) {
        const bh = Math.max(1.5, (probs[i] / 0.52) * maxBarH);
        g.appendChild(
          mkSvg('rect', {
            x: bx.toFixed(2),
            y: (baseY - bh).toFixed(2),
            width: barW,
            height: bh.toFixed(2),
            rx: 1,
            ry: 1,
            class: i === 2 ? 'mini-bar-peak' : 'mini-bar'
          })
        );
        bx += barW + gap;
      }
      parentG.appendChild(g);
      return;
    }

    let sampled;
    if (kind === 'plot-sigmoid') {
      sampled = sampleCurve((x) => 1 / (1 + Math.exp(-x)), -5, 5, -0.15, 1.15, 28, pw, ph);
      const y1 = sampled.mapY(1);
      g.appendChild(mkSvg('line', { x1: 2, y1: y1.toFixed(2), x2: pw - 2, y2: y1.toFixed(2), class: 'mini-asymptote' }));
    } else if (kind === 'plot-silu') {
      sampled = sampleCurve((x) => x / (1 + Math.exp(-x)), -4.5, 3.8, -0.85, 3.6, 28, pw, ph);
    } else {
      sampled = sampleCurve((x) => Math.max(0, x), -3, 3, -0.5, 3.2, 28, pw, ph);
    }

    g.appendChild(mkSvg('line', { x1: 2, y1: sampled.y0.toFixed(2), x2: pw - 2, y2: sampled.y0.toFixed(2), class: 'mini-axis' }));
    g.appendChild(mkSvg('line', { x1: sampled.x0.toFixed(2), y1: 2, x2: sampled.x0.toFixed(2), y2: ph - 2, class: 'mini-axis' }));
    g.appendChild(mkSvg('path', { d: sampled.fillD, class: 'mini-fill' }));
    g.appendChild(mkSvg('path', { d: sampled.lineD, class: 'mini-curve' }));
    parentG.appendChild(g);
  }

  function renderMathQKInto(mkSvg, g, box, def) {
    const cx = box.w / 2;
    const denomText = String(def.mathDenom || 'd');

    const num = mkSvg('text', {
      x: cx,
      y: 16.5,
      'text-anchor': 'middle',
      class: 'math-var'
    });
    const tQ = mkSvg('tspan');
    tQ.textContent = 'Q K';
    const tT = mkSvg('tspan', { dy: '-4.5', class: 'math-sup' });
    tT.textContent = 'T';
    num.appendChild(tQ);
    num.appendChild(tT);
    g.appendChild(num);

    g.appendChild(
      mkSvg('line', {
        x1: cx - 24,
        y1: 22.5,
        x2: cx + 24,
        y2: 22.5,
        class: 'math-line'
      })
    );

    const dw = Math.max(12, denomText.length * 7.5 + 4);
    const rx = cx - (dw + 10) / 2;
    const radPath = `M ${rx} 32.5 L ${rx + 2.5} 32.5 L ${rx + 5} 38 L ${rx + 9} 26.5 L ${rx + 11 + dw} 26.5`;
    g.appendChild(mkSvg('path', { d: radPath, class: 'math-line' }));

    const den = mkSvg('text', {
      x: rx + 10 + dw / 2,
      y: 37.5,
      'text-anchor': 'middle',
      class: 'math-num'
    });
    den.textContent = denomText;
    g.appendChild(den);
  }

  function renderOperatorCircleInto(mkSvg, g, box, def) {
    const r = box.w / 2;
    g.appendChild(mkSvg('circle', { class: 'face', cx: r, cy: r, r: r - 1 }));
    const lbl = def.label || '+';
    if (lbl === '+') {
      g.appendChild(
        mkSvg('path', {
          class: 'op-glyph',
          d: `M ${r - 4.8} ${r} H ${r + 4.8} M ${r} ${r - 4.8} V ${r + 4.8}`
        })
      );
    } else if (lbl === '×' || lbl === 'x') {
      g.appendChild(
        mkSvg('path', {
          class: 'op-glyph',
          d: `M ${r - 3.8} ${r - 3.8} L ${r + 3.8} ${r + 3.8} M ${r + 3.8} ${r - 3.8} L ${r - 3.8} ${r + 3.8}`
        })
      );
    } else {
      const sym = mkSvg('text', { class: 'op-symbol', x: r, y: r });
      sym.textContent = lbl;
      g.appendChild(sym);
    }
  }

  function appendNodeLabelsInto(mkSvg, g, box, def, xShift) {
    const cx = box.w / 2 + xShift;
    if (def.params) {
      const l1 = mkSvg('text', { class: 'label', x: cx, y: box.h * 0.36 });
      l1.textContent = def.label || '';
      g.appendChild(l1);
      const l2 = mkSvg('text', { class: 'params', x: cx, y: box.h * 0.72 });
      l2.textContent = def.params;
      g.appendChild(l2);
    } else {
      const l1 = mkSvg('text', { class: 'label', x: cx, y: box.h / 2 });
      l1.textContent = def.label || '';
      g.appendChild(l1);
    }
  }

  function buildSvgScene(mkSvg, vp, defs, data, expanded, activeMods, hooks) {
    const layout = layoutDiagram(data, expanded, activeMods);

    const marker = mkSvg('marker', {
      id: 'bl-arrow',
      viewBox: '0 0 8 8',
      refX: '6.6',
      refY: '4',
      markerWidth: '5',
      markerHeight: '5',
      orient: 'auto-start-reverse'
    });
    marker.appendChild(mkSvg('path', { d: 'M 1 1.6 L 6.8 4 L 1 6.4 z', fill: '#64748b' }));
    defs.appendChild(marker);

    for (const grp of layout.placedGroups) {
      const { id, box, def } = grp;
      const fam = def.family || 'structure';
      let cls = `group fam-${fam}`;
      if (def._isCustomActive) cls += ' is-custom';
      const g = mkSvg('g', {
        class: cls,
        'data-id': id,
        transform: `translate(${box.x.toFixed(2)}, ${box.y.toFixed(2)})`
      });

      const hdrPath = `M 0 9 Q 0 0 9 0 L ${box.w - 9} 0 Q ${box.w} 0 ${box.w} 9 L ${box.w} ${CFG.HEADER_H} L 0 ${CFG.HEADER_H} Z`;
      g.appendChild(mkSvg('path', { class: 'group-header-bg', d: hdrPath }));
      g.appendChild(
        mkSvg('rect', {
          class: 'group-box',
          x: 0,
          y: 0,
          width: box.w,
          height: box.h,
          rx: 9,
          ry: 9,
          fill: 'none'
        })
      );
      g.appendChild(
        mkSvg('line', {
          class: 'group-header-line',
          x1: 1,
          y1: CFG.HEADER_H,
          x2: box.w - 1,
          y2: CFG.HEADER_H
        })
      );

      const titleEl = mkSvg('text', {
        class: 'group-title',
        x: box.w / 2,
        y: CFG.HEADER_H / 2
      });
      const tMain = mkSvg('tspan');
      tMain.textContent = def.label || id;
      titleEl.appendChild(tMain);
      if (def.params) {
        const tSub = mkSvg('tspan', { class: 'group-sub' });
        tSub.textContent = `  ·  ${def.params}`;
        titleEl.appendChild(tSub);
      }
      g.appendChild(titleEl);

      if (hooks) {
        g.appendChild(
          mkSvg('rect', {
            class: 'group-hit',
            x: 0,
            y: 0,
            width: box.w,
            height: CFG.HEADER_H
          })
        );
        hooks.attachNodeHandlers(g, id, def);
        if (def.mod && def.modToggle) {
          hooks.appendModToggleBadge(g, box.w - 13, CFG.HEADER_H / 2, def.mod, def._modActive, id);
        }
      }
      vp.appendChild(g);
    }

    const edgeLayer = mkSvg('g', { class: 'edges-layer' });
    for (const edge of layout.placedEdges) {
      const p = mkSvg('path', {
        d: edge.d,
        class: edge.kind === 'skip' ? 'edge-path edge-skip' : 'edge-path'
      });
      if (edge.arrow) p.setAttribute('marker-end', 'url(#bl-arrow)');
      edgeLayer.appendChild(p);
      for (const dot of edge.dots || []) {
        edgeLayer.appendChild(mkSvg('circle', { cx: dot.x, cy: dot.y, r: 2.5, class: 'edge-dot' }));
      }
    }
    vp.appendChild(edgeLayer);

    for (const io of layout.ioLabels) {
      const t = mkSvg('text', { x: io.x, y: io.y, class: 'io-label' });
      t.textContent = io.text;
      vp.appendChild(t);
    }

    for (const item of layout.placedNodes) {
      const { id, box, def } = item;
      const fam = def.family || 'structure';
      const shape = def.shape || 'rect';
      let cls = `node fam-${fam}`;
      if (def.expandable) cls += ' is-expandable';
      if (def._isCustomActive) cls += ' is-custom';
      if (def._isGhosted) cls += ' is-ghosted';

      const g = mkSvg('g', {
        class: cls,
        'data-id': id,
        transform: `translate(${box.x.toFixed(2)}, ${box.y.toFixed(2)})`
      });

      if (shape === 'circle') {
        renderOperatorCircleInto(mkSvg, g, box, def);
      } else if (shape === 'math-qk') {
        g.appendChild(mkSvg('rect', { class: 'face', x: 0, y: 0, width: box.w, height: box.h, rx: 7, ry: 7 }));
        renderMathQKInto(mkSvg, g, box, def);
      } else if (shape === 'trapezoid-up' || shape === 'trapezoid-down') {
        const inset = 14;
        const pts =
          shape === 'trapezoid-up'
            ? [
                { x: inset, y: 0 },
                { x: box.w - inset, y: 0 },
                { x: box.w, y: box.h },
                { x: 0, y: box.h }
              ]
            : [
                { x: 0, y: 0 },
                { x: box.w, y: 0 },
                { x: box.w - inset, y: box.h },
                { x: inset, y: box.h }
              ];
        g.appendChild(mkSvg('path', { class: 'face', d: roundedPolygonPath(pts, 5) }));
        appendNodeLabelsInto(mkSvg, g, box, def, 0);
      } else if (shape.startsWith('plot-')) {
        g.appendChild(mkSvg('rect', { class: 'face', x: 0, y: 0, width: box.w, height: box.h, rx: 7, ry: 7 }));
        renderMiniPlotInto(mkSvg, g, box, shape);
        const lbl = mkSvg('text', { class: 'label', x: 43 + (box.w - 43) / 2, y: box.h / 2 });
        lbl.textContent = def.label;
        g.appendChild(lbl);
      } else {
        g.appendChild(mkSvg('rect', { class: 'face', x: 0, y: 0, width: box.w, height: box.h, rx: 7, ry: 7 }));
        appendNodeLabelsInto(mkSvg, g, box, def, 0);
        if (def.expandable) {
          const cx = box.w - 11;
          const cy = box.h - 8;
          g.appendChild(
            mkSvg('path', {
              class: 'expand-chevron',
              d: `M ${cx - 2.6} ${cy - 1.2} L ${cx} ${cy + 1.4} L ${cx + 2.6} ${cy - 1.2}`
            })
          );
        }
      }

      if (hooks) {
        g.appendChild(mkSvg('rect', { class: 'hit', x: 0, y: 0, width: box.w, height: box.h }));
        hooks.attachNodeHandlers(g, id, def);
        if (def.mod && def.modToggle) {
          hooks.appendModToggleBadge(g, box.w - 2, 2, def.mod, def._modActive, id);
        }
      }
      vp.appendChild(g);
    }

    return layout;
  }

  function escXml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function makeVirtualEl(tag) {
    const el = {
      tag,
      attrs: {},
      children: [],
      textContent: '',
      setAttribute(k, v) {
        el.attrs[k] = String(v);
      },
      appendChild(child) {
        el.children.push(child);
        return child;
      },
      toXml(indent) {
        const pad = ' '.repeat(indent);
        const attrStr = Object.entries(el.attrs)
          .map(([k, v]) => ` ${k}="${escXml(v)}"`)
          .join('');
        if (el.children.length === 0 && !el.textContent) {
          return `${pad}<${el.tag}${attrStr}/>`;
        }
        if (el.children.length === 0) {
          if (el.tag === 'style') {
            return `${pad}<style><![CDATA[\n${el.textContent}\n${pad}]]></style>`;
          }
          return `${pad}<${el.tag}${attrStr}>${escXml(el.textContent)}</${el.tag}>`;
        }
        const inner = el.children.map((c) => c.toXml(indent + 2)).join('\n');
        return `${pad}<${el.tag}${attrStr}>\n${inner}\n${pad}</${el.tag}>`;
      }
    };
    return el;
  }

  function exportStaticSvg(data, svgCssText, options) {
    const opts = options || {};
    const activeMods = opts.activeMods || defaultActiveMods(data);
    let expanded = opts.expanded;
    if (!expanded) {
      expanded = new Set();
      for (const [id, def] of Object.entries(data.nodes || {})) {
        const resolved = resolveNodeDef(id, data.nodes, activeMods);
        if (resolved && resolved.expandable && def.defaultOpen) {
          expanded.add(id);
        }
      }
    }
    const mkSvg = createSvgHelper((_ns, tag) => makeVirtualEl(tag));
    const defs = mkSvg('defs');
    const vp = mkSvg('g', { id: 'viewport' });
    const layout = buildSvgScene(mkSvg, vp, defs, data, expanded, activeMods, null);

    const w = Math.ceil(layout.width);
    const h = Math.ceil(layout.height);
    const svg = mkSvg('svg', {
      xmlns: SVG_NS,
      width: w,
      height: h,
      viewBox: `0 0 ${w} ${h}`,
      role: 'img',
      'aria-label': data.title || 'Architecture Diagram',
      style: 'font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", sans-serif; background: #ffffff;'
    });
    const styleEl = makeVirtualEl('style');
    styleEl.textContent = svgCssText || '';
    svg.appendChild(styleEl);
    svg.appendChild(defs);
    svg.appendChild(mkSvg('rect', { x: 0, y: 0, width: w, height: h, fill: '#ffffff', rx: 10, ry: 10 }));
    svg.appendChild(vp);
    return svg.toXml(0) + '\n';
  }

  // Export for headless tests & static SVG export in Node.js
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { layoutDiagram, collectParentMap, resolveNodeDef, exportStaticSvg };
    return;
  }

  // ---------------- Browser Webview Runtime ----------------
  const vscode = typeof acquireVsCodeApi === 'function' ? acquireVsCodeApi() : null;

  const appEl = document.getElementById('app');
  const leftPane = document.getElementById('left-pane');
  const rightPane = document.getElementById('right-pane');
  const splitter = document.getElementById('splitter');
  const splitterDetail = document.getElementById('splitter-detail');
  const detailPane = document.getElementById('detail-pane');
  const detailTitle = document.getElementById('detail-title');
  const detailJump = document.getElementById('detail-jump');
  const detailClose = document.getElementById('detail-close');
  const detailPre = document.getElementById('detail-pre');
  const canvasEl = document.getElementById('diagram-canvas');
  const codePre = document.getElementById('code-pre');
  const btnOut = document.getElementById('btn-zoom-out');
  const btnFit = document.getElementById('btn-zoom-fit');
  const btnIn = document.getElementById('btn-zoom-in');

  const state = {
    data: null,
    expanded: new Set(),
    activeMods: new Set(),
    parentOf: {},
    selectedId: null,
    selectSource: 'diagram',
    detailId: null,
    layout: null,
    zoom: 1,
    panX: 0,
    panY: 0,
    svgEl: null,
    viewportG: null
  };

  function elSvg(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        el.setAttribute(k, String(v));
      }
    }
    return el;
  }

  function openSourceLocation(file, line) {
    if (!file) return;
    const ln = line || 1;
    if (vscode) {
      vscode.postMessage({ type: 'openSource', file, line: ln });
      return;
    }
    const webCfg = typeof window !== 'undefined' ? window.__BYHAND_WEB__ : null;
    if (webCfg && webCfg.githubRepo) {
      let rel = String(file).replace(/^[/\\]+/, '');
      if (webCfg.repoPrefix && rel.startsWith(webCfg.repoPrefix)) {
        rel = rel.slice(webCfg.repoPrefix.length);
      }
      const branch = webCfg.branch || 'main';
      const url = `https://github.com/${webCfg.githubRepo}/blob/${branch}/${rel}#L${ln}`;
      window.open(url, '_blank', 'noopener,noreferrer');
    }
  }

  function applyTransform(animate) {
    if (!state.viewportG) return;
    state.viewportG.classList.toggle('fit-animate', Boolean(animate));
    state.viewportG.setAttribute(
      'transform',
      `translate(${state.panX.toFixed(2)}, ${state.panY.toFixed(2)}) scale(${state.zoom.toFixed(4)})`
    );
    btnFit.textContent = `${Math.round(state.zoom * 100)}%`;
  }

  function fitToPanel(animate) {
    if (!state.layout) return;
    const rect = canvasEl.getBoundingClientRect();
    const availW = Math.max(200, rect.width - 32);
    const availH = Math.max(200, rect.height - 32);
    const sx = availW / state.layout.width;
    const sy = availH / state.layout.height;
    const scale = Math.max(0.24, Math.min(1.28, Math.min(sx, sy)));
    state.zoom = scale;
    state.panX = (rect.width - state.layout.width * scale) / 2;
    state.panY = (rect.height - state.layout.height * scale) / 2;
    applyTransform(animate);
  }

  function zoomAt(factor, cx, cy) {
    const rect = canvasEl.getBoundingClientRect();
    const px = cx !== undefined ? cx - rect.left : rect.width / 2;
    const py = cy !== undefined ? cy - rect.top : rect.height / 2;
    const nextZoom = Math.max(0.22, Math.min(3.0, state.zoom * factor));
    const ratio = nextZoom / state.zoom;
    state.panX = px - (px - state.panX) * ratio;
    state.panY = py - (py - state.panY) * ratio;
    state.zoom = nextZoom;
    applyTransform(false);
  }

  function appendModToggleBadge(parentG, cx, cy, modId, isOn, anchorNodeId) {
    const btn = elSvg('g', {
      class: isOn ? 'mod-btn is-on' : 'mod-btn is-off',
      transform: `translate(${cx.toFixed(2)}, ${cy.toFixed(2)})`
    });
    btn.appendChild(elSvg('circle', { class: 'mod-btn-bg', cx: 0, cy: 0, r: 7.2 }));
    if (isOn) {
      btn.appendChild(elSvg('path', { class: 'mod-btn-glyph', d: 'M -3.2 0 H 3.2' }));
    } else {
      btn.appendChild(elSvg('path', { class: 'mod-btn-glyph', d: 'M -3.2 0 H 3.2 M 0 -3.2 V 3.2' }));
    }
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleMod(modId, anchorNodeId);
    });
    btn.addEventListener('dblclick', (e) => e.stopPropagation());
    parentG.appendChild(btn);
  }

  function renderModPill() {
    const existing = document.getElementById('mod-pill');
    const mods = (state.data && state.data.mods) || [];
    if (mods.length === 0) {
      if (existing) existing.remove();
      return;
    }
    const pill = existing || document.createElement('div');
    pill.id = 'mod-pill';
    pill.className = 'mod-pill';
    pill.setAttribute('role', 'toolbar');
    pill.setAttribute('aria-label', 'Baseline vs Final preset');
    pill.innerHTML = '';

    const onCount = mods.filter((m) => state.activeMods.has(m.id)).length;

    const btnBase = document.createElement('button');
    btnBase.type = 'button';
    btnBase.className = onCount === 0 ? 'is-active-base' : '';
    const dotB = document.createElement('span');
    dotB.className = 'mod-dot dot-base';
    btnBase.appendChild(dotB);
    btnBase.appendChild(document.createTextNode('Baseline'));
    btnBase.addEventListener('click', (e) => {
      e.stopPropagation();
      setAllMods(false);
    });

    const btnFinal = document.createElement('button');
    btnFinal.type = 'button';
    btnFinal.className = onCount === mods.length ? 'is-active-final' : '';
    const dotF = document.createElement('span');
    dotF.className = 'mod-dot dot-custom';
    btnFinal.appendChild(dotF);
    btnFinal.appendChild(document.createTextNode('Final'));
    btnFinal.addEventListener('click', (e) => {
      e.stopPropagation();
      setAllMods(true);
    });

    const cnt = document.createElement('span');
    cnt.className = 'mod-count';
    cnt.textContent = `${onCount}/${mods.length}`;

    pill.appendChild(btnBase);
    pill.appendChild(btnFinal);
    pill.appendChild(cnt);

    if (!existing) {
      leftPane.appendChild(pill);
    }
  }

  function renderDiagram() {
    if (!state.data) return;
    canvasEl.innerHTML = '';

    const svg = elSvg('svg', { role: 'img', 'aria-label': state.data.title || 'Architecture Diagram' });
    const defs = elSvg('defs');
    svg.appendChild(defs);

    const vp = elSvg('g', { id: 'viewport' });
    svg.appendChild(vp);

    const mkSvg = createSvgHelper((ns, tag) => document.createElementNS(ns, tag));
    state.layout = buildSvgScene(mkSvg, vp, defs, state.data, state.expanded, state.activeMods, {
      attachNodeHandlers,
      appendModToggleBadge
    });

    const hintLayer = elSvg('g', { id: 'hint-layer' });
    vp.appendChild(hintLayer);

    canvasEl.appendChild(svg);
    state.svgEl = svg;
    state.viewportG = vp;

    svg.addEventListener('click', (e) => {
      if (e.target === svg) {
        clearSelection();
      }
    });

    updateHighlights();
  }

  function attachNodeHandlers(el, nodeId, def) {
    el.addEventListener('click', (e) => {
      e.stopPropagation();
      leftPane.focus({ preventScroll: true });
      if (e.shiftKey && def && def.source) {
        openSourceLocation(def.source.file, def.source.line);
        return;
      }
      selectNode(nodeId, 'diagram', true);
    });

    el.addEventListener('dblclick', (e) => {
      e.stopPropagation();
      if (def && def.expandable) {
        toggleExpand(nodeId);
      } else if (def && def.source) {
        openSourceLocation(def.source.file, def.source.line);
      }
    });
  }

  function rerenderPreservingAnchor(anchorId, renderFn) {
    const oldBox =
      anchorId && state.layout && state.layout.boxes && state.layout.boxes[anchorId]
        ? { ...state.layout.boxes[anchorId] }
        : null;
    renderFn();
    const newBox =
      anchorId && state.layout && state.layout.boxes ? state.layout.boxes[anchorId] : null;
    if (oldBox && newBox) {
      const oldCx = oldBox.x + oldBox.w / 2;
      const newCx = newBox.x + newBox.w / 2;
      state.panX += (oldCx - newCx) * state.zoom;
      state.panY += (oldBox.y - newBox.y) * state.zoom;
    }
    applyTransform(false);
  }

  function panIntoViewIfNeeded(nodeId) {
    const box = nodeId && state.layout && state.layout.boxes && state.layout.boxes[nodeId];
    if (!box) return;
    const rect = canvasEl.getBoundingClientRect();
    const pad = 28;
    const left = state.panX + box.x * state.zoom;
    const right = state.panX + (box.x + box.w) * state.zoom;
    const top = state.panY + box.y * state.zoom;
    const bottom = state.panY + (box.y + box.h) * state.zoom;
    let dx = 0;
    let dy = 0;
    if (right - left > rect.width - pad * 2) {
      dx = rect.width / 2 - (left + right) / 2;
    } else if (left < pad) {
      dx = pad - left;
    } else if (right > rect.width - pad) {
      dx = rect.width - pad - right;
    }
    if (bottom - top > rect.height - pad * 2) {
      dy = pad - top;
    } else if (top < pad) {
      dy = pad - top;
    } else if (bottom > rect.height - pad) {
      dy = rect.height - pad - bottom;
    }
    if (Math.abs(dx) > 1 || Math.abs(dy) > 1) {
      state.panX += dx;
      state.panY += dy;
      applyTransform(true);
    }
  }

  function findVisibleAnchor(nodeId) {
    const boxes = state.layout && state.layout.boxes;
    if (!boxes) return null;
    let cur = nodeId;
    while (cur) {
      if (boxes[cur]) return cur;
      cur = state.parentOf[cur];
    }
    return null;
  }

  function toggleMod(modId, anchorNodeId) {
    if (!state.data) return;
    if (state.activeMods.has(modId)) {
      state.activeMods.delete(modId);
    } else {
      state.activeMods.add(modId);
    }
    state.parentOf = collectParentMap(state.data, state.activeMods);
    syncDetailForSelection(state.selectedId);
    rerenderPreservingAnchor(anchorNodeId || state.selectedId, () => {
      renderModPill();
      renderCodePane();
      renderDetailPane();
      renderDiagram();
    });
  }

  function setAllMods(enableAll) {
    if (!state.data || !state.data.mods) return;
    state.activeMods = new Set();
    if (enableAll) {
      for (const m of state.data.mods) state.activeMods.add(m.id);
    }
    state.parentOf = collectParentMap(state.data, state.activeMods);
    syncDetailForSelection(state.selectedId);
    rerenderPreservingAnchor(state.selectedId || 'root', () => {
      renderModPill();
      renderCodePane();
      renderDetailPane();
      renderDiagram();
    });
  }

  function toggleExpand(nodeId) {
    const def = resolveNodeDef(nodeId, state.data && state.data.nodes, state.activeMods);
    if (!def || !def.expandable) return;
    if (state.expanded.has(nodeId)) {
      state.expanded.delete(nodeId);
    } else {
      state.expanded.add(nodeId);
    }
    state.selectedId = nodeId;
    state.selectSource = 'diagram';
    syncDetailForSelection(nodeId);
    rerenderPreservingAnchor(nodeId, () => renderDiagram());
  }

  function expandAncestors(nodeId) {
    let cur = state.parentOf[nodeId];
    let changed = false;
    while (cur) {
      const def = resolveNodeDef(cur, state.data.nodes, state.activeMods);
      if (def && def.expandable && !state.expanded.has(cur)) {
        state.expanded.add(cur);
        changed = true;
      }
      cur = state.parentOf[cur];
    }
    return changed;
  }

  function resolveDetailId(nodeId) {
    if (!nodeId || !state.data || !state.data.snippets) return null;
    const parent = state.parentOf[nodeId];
    if (!parent || parent === 'root' || !state.expanded.has(parent)) {
      return null;
    }
    const def = resolveNodeDef(nodeId, state.data.nodes, state.activeMods);
    if (def && def.detail && state.data.snippets[def.detail]) {
      return def.detail;
    }
    const pDef = resolveNodeDef(parent, state.data.nodes, state.activeMods);
    if (pDef && pDef.detail && state.data.snippets[pDef.detail]) {
      return pDef.detail;
    }
    return null;
  }

  function syncDetailForSelection(nodeId) {
    const nextDetailId = resolveDetailId(nodeId);
    const wasOpen = Boolean(state.detailId);
    if (nextDetailId !== state.detailId) {
      state.detailId = nextDetailId;
      if (appEl) {
        appEl.classList.toggle('has-detail', Boolean(nextDetailId));
      }
      renderDetailPane();
      if (!wasOpen && nextDetailId && nodeId) {
        requestAnimationFrame(() => panIntoViewIfNeeded(nodeId));
      }
    }
  }

  function closeDetailPane() {
    if (!state.detailId) return;
    state.detailId = null;
    if (appEl) {
      appEl.classList.remove('has-detail');
    }
    if (detailPre) detailPre.innerHTML = '';
  }

  function selectNode(nodeId, source, scrollCode) {
    state.selectedId = nodeId;
    state.selectSource = source;
    if (source === 'code' || source === 'detail') {
      const anchor = findVisibleAnchor(nodeId);
      const expandedAny = expandAncestors(nodeId);
      if (expandedAny) {
        rerenderPreservingAnchor(anchor, () => renderDiagram());
      }
      panIntoViewIfNeeded(nodeId);
    }
    syncDetailForSelection(nodeId);
    const doScrollCode = source !== 'code' && (Boolean(scrollCode) || source === 'detail');
    const doScrollDetail = source !== 'detail';
    updateHighlights(doScrollCode, doScrollDetail);
  }

  function clearSelection() {
    state.selectedId = null;
    closeDetailPane();
    updateHighlights(false, false);
  }

  function scrollPaneToRow(scrollPane, rowEl) {
    if (!scrollPane || !rowEl) return;
    const paneRect = scrollPane.getBoundingClientRect();
    const rowRect = rowEl.getBoundingClientRect();
    if (paneRect.height <= 0) return;
    const targetTop =
      scrollPane.scrollTop +
      (rowRect.top - paneRect.top) -
      scrollPane.clientHeight / 2 +
      rowRect.height / 2;
    scrollPane.scrollTo({ top: Math.max(0, targetTop), behavior: 'smooth' });
  }

  function highlightLinesInContainer(container, scrollPane, selectedId, parentOf, fallbackToAncestor, scrollIntoView) {
    if (!container) return;
    const lines = container.querySelectorAll('.code-line');
    let matchId = selectedId;
    const hasMatchFor = (id) => {
      if (!id) return false;
      for (const lineEl of lines) {
        const ids = (lineEl.dataset.nodes || '').split(',').filter(Boolean);
        if (ids.includes(id)) return true;
      }
      return false;
    };
    if (matchId && fallbackToAncestor && !hasMatchFor(matchId)) {
      let cur = parentOf[matchId];
      while (cur) {
        if (hasMatchFor(cur)) {
          matchId = cur;
          break;
        }
        cur = parentOf[cur];
      }
    }
    let firstMatched = null;
    for (const lineEl of lines) {
      const ids = (lineEl.dataset.nodes || '').split(',').filter(Boolean);
      const hit = Boolean(matchId && ids.includes(matchId));
      lineEl.classList.toggle('sel', hit);
      if (hit && !firstMatched) firstMatched = lineEl;
    }
    if (scrollIntoView && firstMatched) {
      scrollPaneToRow(scrollPane, firstMatched);
    }
  }

  function updateHighlights(scrollCode, scrollDetail) {
    if (!state.svgEl) return;
    const allNodes = state.svgEl.querySelectorAll('.node, .group');
    for (const el of allNodes) {
      el.classList.remove('sel', 'code-sel');
    }

    const hintLayer = state.svgEl.querySelector('#hint-layer');
    if (hintLayer) hintLayer.innerHTML = '';

    if (state.selectedId) {
      const target = state.svgEl.querySelector(`[data-id="${CSS.escape(state.selectedId)}"]`);
      if (target) {
        target.classList.add(state.selectSource === 'code' || state.selectSource === 'detail' ? 'code-sel' : 'sel');
        const def = resolveNodeDef(state.selectedId, state.data.nodes, state.activeMods);
        const box = state.layout && state.layout.boxes[state.selectedId];
        if (def && def.expandable && box && hintLayer) {
          const isOpen = state.expanded.has(state.selectedId);
          const pillW = 104;
          const pillH = 24;
          const px = box.x + box.w + 8;
          const py = box.y + (isOpen ? 1 : (box.h - pillH) / 2);
          const hg = elSvg('g', { transform: `translate(${px}, ${py})` });
          hg.appendChild(elSvg('rect', { class: 'hint-pill-bg', x: 0, y: 0, width: pillW, height: pillH, rx: 6, ry: 6 }));
          const t = elSvg('text', { class: 'hint-pill-text', x: 9, y: 15.5 });
          const s1 = elSvg('tspan');
          s1.textContent = '↵ ';
          const s2 = elSvg('tspan', { class: 'hint-pill-bold' });
          s2.textContent = 'Enter ';
          const s3 = elSvg('tspan');
          s3.textContent = isOpen ? 'to close' : 'to open';
          t.appendChild(s1);
          t.appendChild(s2);
          t.appendChild(s3);
          hg.appendChild(t);
          hintLayer.appendChild(hg);
        }
      }
    }

    highlightLinesInContainer(codePre, rightPane, state.selectedId, state.parentOf, true, scrollCode);
    highlightLinesInContainer(detailPre, detailPane, state.selectedId, state.parentOf, false, scrollDetail);
  }

  const PY_KEYWORDS = new Set([
    'class', 'def', 'return', 'if', 'elif', 'else', 'for', 'in', 'not', 'and', 'or',
    'None', 'True', 'False', 'import', 'from', 'as', 'with', 'raise', 'pass'
  ]);

  function appendHighlightedLine(container, text) {
    const cmtIdx = text.indexOf('#');
    const codePart = cmtIdx >= 0 ? text.slice(0, cmtIdx) : text;
    const cmtPart = cmtIdx >= 0 ? text.slice(cmtIdx) : '';

    const tokenRe = /("[^"]*"|'[^']*'|\b[A-Za-z_][A-Za-z0-9_]*\b|\b\d+(?:\.\d+)?\b)/g;
    let last = 0;
    let m;
    while ((m = tokenRe.exec(codePart)) !== null) {
      if (m.index > last) {
        container.appendChild(document.createTextNode(codePart.slice(last, m.index)));
      }
      const tok = m[0];
      const span = document.createElement('span');
      if (tok[0] === '"' || tok[0] === "'") {
        span.className = 'tok-str';
      } else if (/^\d/.test(tok)) {
        span.className = 'tok-num';
      } else if (PY_KEYWORDS.has(tok)) {
        span.className = 'tok-kw';
      } else if (tok === 'self') {
        span.className = 'tok-self';
      } else if (/^[A-Z][A-Za-z0-9_]*$/.test(tok)) {
        span.className = 'tok-cls';
      } else if (codePart[tokenRe.lastIndex] === '(') {
        span.className = 'tok-fn';
      }
      span.textContent = tok;
      container.appendChild(span);
      last = tokenRe.lastIndex;
    }
    if (last < codePart.length) {
      container.appendChild(document.createTextNode(codePart.slice(last)));
    }
    if (cmtPart) {
      const cmtSpan = document.createElement('span');
      cmtSpan.className = 'tok-cmt';
      cmtSpan.textContent = cmtPart;
      container.appendChild(cmtSpan);
    }
  }

  function renderCodeLinesInto(container, rawLines, opts) {
    if (!container) return;
    const sourceTag = (opts && opts.sourceTag) || 'code';
    const baseLine = (opts && opts.baseLine) || 1;
    container.innerHTML = '';
    const lines = (rawLines || []).filter((item) => {
      if (!item.mod) return true;
      const isOn = state.activeMods.has(item.mod);
      return item.when === 'off' ? !isOn : isOn;
    });

    for (let i = 0; i < lines.length; i++) {
      const item = lines[i];
      const row = document.createElement('div');
      const nodeIds = Array.isArray(item.nodeIds) ? item.nodeIds : [];
      let rowCls = nodeIds.length > 0 ? 'code-line linked' : 'code-line';
      if (item.mod && state.activeMods.has(item.mod)) {
        rowCls += ' is-custom-line';
      }
      const lineNum = item.line || (baseLine + i);
      row.className = rowCls;
      row.dataset.line = String(lineNum);
      row.dataset.nodes = nodeIds.join(',');

      const ln = document.createElement('span');
      ln.className = 'code-ln';
      ln.textContent = String(lineNum);
      row.appendChild(ln);

      const txt = document.createElement('span');
      txt.className = 'code-text';
      appendHighlightedLine(txt, item.text || '');
      row.appendChild(txt);

      if (item.jump && item.jump.file) {
        const badge = document.createElement('span');
        badge.className = 'src-jump';
        const shortFile = item.jump.file.split('/').slice(-2).join('/');
        badge.textContent = `↗ ${shortFile}:${item.jump.line || 1}`;
        badge.title = vscode
          ? `Open ${item.jump.file}:${item.jump.line || 1} beside`
          : `Open ${shortFile}:${item.jump.line || 1} on GitHub`;
        badge.addEventListener('click', (e) => {
          e.stopPropagation();
          openSourceLocation(item.jump.file, item.jump.line);
        });
        row.appendChild(badge);
      }

      if (nodeIds.length > 0) {
        row.addEventListener('click', () => {
          selectNode(nodeIds[0], sourceTag, false);
        });
      }

      container.appendChild(row);
    }
  }

  function renderCodePane() {
    renderCodeLinesInto(codePre, (state.data && state.data.code) || [], { sourceTag: 'code', baseLine: 1 });
  }

  function renderDetailPane() {
    if (!detailPre || !state.detailId || !state.data || !state.data.snippets) return;
    const snip = state.data.snippets[state.detailId];
    if (!snip) {
      closeDetailPane();
      return;
    }
    if (detailPane) detailPane.scrollTop = 0;
    if (detailTitle) {
      detailTitle.textContent = snip.title || state.detailId;
    }
    if (detailJump) {
      if (snip.file) {
        const shortFile = snip.file.split('/').slice(-2).join('/');
        detailJump.textContent = `↗ ${shortFile}:${snip.line || 1}`;
        detailJump.style.display = 'inline-block';
        detailJump.onclick = (e) => {
          e.stopPropagation();
          openSourceLocation(snip.file, snip.line || 1);
        };
      } else {
        detailJump.style.display = 'none';
        detailJump.onclick = null;
      }
    }
    renderCodeLinesInto(detailPre, snip.lines || [], {
      sourceTag: 'detail',
      baseLine: snip.startLine || 1
    });
  }

  function loadData(data) {
    state.data = data;
    state.activeMods = defaultActiveMods(data);
    state.parentOf = collectParentMap(data, state.activeMods);
    state.expanded = new Set();
    for (const [id, def] of Object.entries(data.nodes || {})) {
      const resolved = resolveNodeDef(id, data.nodes, state.activeMods);
      if (resolved && resolved.expandable && def.defaultOpen) {
        state.expanded.add(id);
      }
    }
    state.selectedId = null;
    closeDetailPane();
    renderModPill();
    renderCodePane();
    renderDiagram();
    requestAnimationFrame(() => fitToPanel(false));
  }

  let isPanning = false;
  let panStartX = 0;
  let panStartY = 0;
  let origPanX = 0;
  let origPanY = 0;

  leftPane.addEventListener('mousedown', (e) => {
    if (e.button !== 0 || e.target.closest('.zoom-pill') || e.target.closest('.mod-pill')) return;
    isPanning = true;
    leftPane.classList.add('panning');
    panStartX = e.clientX;
    panStartY = e.clientY;
    origPanX = state.panX;
    origPanY = state.panY;
  });

  window.addEventListener('mousemove', (e) => {
    if (!isPanning) return;
    state.panX = origPanX + (e.clientX - panStartX);
    state.panY = origPanY + (e.clientY - panStartY);
    applyTransform(false);
  });

  window.addEventListener('mouseup', () => {
    if (isPanning) {
      isPanning = false;
      leftPane.classList.remove('panning');
    }
  });

  leftPane.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.1 : 1 / 1.1;
      zoomAt(factor, e.clientX, e.clientY);
    },
    { passive: false }
  );

  btnOut.addEventListener('click', () => zoomAt(1 / 1.18));
  btnIn.addEventListener('click', () => zoomAt(1.18));
  btnFit.addEventListener('click', () => fitToPanel(true));

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && state.selectedId) {
      const def = resolveNodeDef(state.selectedId, state.data && state.data.nodes, state.activeMods);
      if (def && def.expandable) {
        e.preventDefault();
        toggleExpand(state.selectedId);
      }
    } else if (e.key === 'Escape') {
      clearSelection();
    } else if (e.key === '0') {
      fitToPanel(true);
    } else if (e.key === '=' || e.key === '+') {
      zoomAt(1.15);
    } else if (e.key === '-') {
      zoomAt(1 / 1.15);
    }
  });

  if (detailClose) {
    detailClose.addEventListener('click', (e) => {
      e.stopPropagation();
      closeDetailPane();
    });
  }

  let splittingMode = null;
  splitter.addEventListener('mousedown', (e) => {
    e.preventDefault();
    splittingMode = 'main';
    splitter.classList.add('dragging');
  });
  if (splitterDetail) {
    splitterDetail.addEventListener('mousedown', (e) => {
      e.preventDefault();
      splittingMode = 'detail';
      splitterDetail.classList.add('dragging');
    });
  }
  window.addEventListener('mousemove', (e) => {
    if (!splittingMode || !appEl) return;
    const totalW = Math.max(400, window.innerWidth);
    if (splittingMode === 'main') {
      if (state.detailId) {
        const leftPct = Math.max(22, Math.min(62, (e.clientX / totalW) * 100));
        appEl.style.setProperty('--detail-left-w', `${leftPct.toFixed(2)}%`);
      } else {
        const leftPct = Math.max(25, Math.min(75, (e.clientX / totalW) * 100));
        appEl.style.setProperty('--left-w', `${leftPct.toFixed(2)}%`);
      }
    } else if (splittingMode === 'detail' && state.detailId) {
      const leftW = leftPane.getBoundingClientRect().width;
      const midPx = Math.max(180, e.clientX - leftW - 5);
      const maxMidPx = Math.max(180, totalW - leftW - 220);
      const midPct = Math.max(15, Math.min((maxMidPx / totalW) * 100, (midPx / totalW) * 100));
      appEl.style.setProperty('--detail-mid-w', `${midPct.toFixed(2)}%`);
    }
  });
  window.addEventListener('mouseup', () => {
    if (splittingMode) {
      splittingMode = null;
      splitter.classList.remove('dragging');
      if (splitterDetail) splitterDetail.classList.remove('dragging');
    }
  });

  window.addEventListener('resize', () => fitToPanel(false));

  window.addEventListener('message', (event) => {
    const msg = event.data;
    if (!msg) return;
    if (msg.type === 'load' && msg.data) {
      loadData(msg.data);
    } else if (msg.type === 'error') {
      canvasEl.innerHTML = `<div class="error-banner">Failed to parse .byhand.json:\n${msg.message}</div>`;
    }
  });

  if (vscode) {
    vscode.postMessage({ type: 'ready' });
  } else if (typeof window !== 'undefined' && window.__BYHAND_WEB__ && window.__BYHAND_WEB__.dataUrl) {
    if (window.__BYHAND_WEB__.title) {
      document.title = window.__BYHAND_WEB__.title;
    }
    fetch(window.__BYHAND_WEB__.dataUrl)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} loading ${window.__BYHAND_WEB__.dataUrl}`);
        return res.json();
      })
      .then((data) => loadData(data))
      .catch((err) => {
        canvasEl.innerHTML = `<div class="error-banner">Failed to load architecture:\n${err.message}</div>`;
      });
  }
})();

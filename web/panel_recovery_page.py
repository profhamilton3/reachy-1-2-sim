"""The recovery card of the command page (#213 stage B): its style, markup and
script, kept out of `camera_server.py`'s big string and inserted into it.

WHAT THE CARD SHOWS (normal mode): the trigger and the goal; the proposal set in
rank order with, for each proposal, what it does, whether its checks passed and
the numbers behind them (the #55 verdict, the REST exemptions it relies on), the
look (poses, coverage, unseen points, the stereo views by `sim_step`) and ITS OWN
confirm button; the refused list with the reason of each; the flight with its
stops and forces.  A confirm button is enabled only for a proposal whose look
proceeded and that has not been confirmed.

WHAT IT DOES NOT SHOW: no override control (the override does not exist until
#214a), no rating prompt, no learned edge.  The note says so.

All text from the server is put in with `textContent`, never as markup.  The
script is plain ES5 like the rest of the page.
"""

CSS = r"""
    /* RECOVERY (issue #213, normal mode) */
    #recovery { max-width: 936px; margin: 0 auto 32px; }
    #recovery .rec { border: 1px solid #2b3a63; border-radius: 4px; padding: 8px;
                     margin-top: 8px; font-size: .72em; line-height: 1.6; }
    #recovery .prop { background: #10253f; border: 1px solid #2b3a63;
                      border-radius: 4px; padding: 7px 9px; margin-top: 6px; }
    #recovery .prop.refusedlook { opacity: .75; }
    #recovery .why { color: #8a95b2; }
    #recovery .pass { color: #81c784; } #recovery .fail { color: #e57373; }
    #recovery .acts { margin-top: 6px; display: flex; gap: 6px; flex-wrap: wrap; }
    #recovery .thumbs img { max-width: 160px; margin-right: 4px; }
    #recovery .mode { font-size: .66em; color: #8a95b2; margin-top: 8px; }
"""

HTML = r"""
    <div class="card" id="recovery" hidden>
      <div class="cardhead">
        <h2>RECOVER THE ARM</h2>
        <span class="badge" id="recmode">normal mode</span>
      </div>
      <div class="acts" id="recstart"></div>
      <div id="recitems"></div>
      <div class="mode" id="recnote"></div>
    </div>
"""

SCRIPT = r"""
  <script>
  (function () {
    var card = document.getElementById('recovery');
    var itemsEl = document.getElementById('recitems');
    var startEl = document.getElementById('recstart');
    var noteEl = document.getElementById('recnote');
    var last = null, timer = null;

    function el(tag, cls, text) {
      var e = document.createElement(tag);
      if (cls) { e.className = cls; }
      if (text !== undefined) { e.textContent = text; }
      return e;
    }

    function post(path, body) {
      return fetch(path, {method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body)})
        .then(function (r) { return r.json().then(function (d) { return {ok: r.ok, d: d}; }); })
        .then(function (res) {
          if (!res.ok) { noteEl.textContent = res.d.error || 'That was refused.'; }
          refresh();
        }).catch(function () { noteEl.textContent = 'Could not reach the server.'; });
    }

    function failedTask() {
      var t = window.__reachyTask;
      if (!t || t.state !== 'failed') { return null; }
      var ev = t.execution_evidence || {};
      var stuck = ev.recovery_needed || (ev.crane && (ev.crane.withdrawal || ev.crane.halt));
      return stuck ? t : null;
    }

    function renderStart() {
      startEl.textContent = '';
      var t = failedTask();
      if (!t) { return; }
      var b = el('button', '', 'Plan a recovery for the failed instruction');
      b.onclick = function () {
        var ev = t.execution_evidence || {};
        post('/recovery/plan', {task_id: t.task_id,
          trigger: {code: ev.recovery_needed ? 'RecoveryNeeded' : 'withdrawal refused',
                    text: t.detail || ''}});
      };
      startEl.appendChild(b);
    }

    function renderProposal(rec, p) {
      var box = el('div', 'prop' + (p.look_decision && p.look_decision.action === 'refuse'
                                    ? ' refusedlook' : ''));
      var v = (p.checks && p.checks.verdict) || {};
      box.appendChild(el('div', '', '#' + p.rank + '  ' + p.id + '  → ' +
        p.arrival_posture + (p.then && p.then.length ? ', then ' + p.then.join(' ') : '')));
      box.appendChild(el('div', v.passed ? 'pass' : 'fail',
        'checks: ' + (v.passed ? 'every rule passed' : 'failed') +
        ' (rule version ' + v.retreat_rule_version + ')'));
      var ex = (v.table_exemptions || []);
      if (ex.length) {
        box.appendChild(el('div', 'why', 'relies on the declared REST contacts: ' +
          ex.map(function (e) { return e.link + ' (' + e.reasons.join(' + ') + ')'; }).join('; ')));
      }
      var ld = p.look_decision || {};
      var lk = el('div', ld.action === 'proceed' ? 'pass' : (ld.action === 'refuse' ? 'fail' : 'why'),
        'look: ' + (p.look_state || 'not taken') + (ld.reason ? ' — ' + ld.reason : '') +
        (ld.coverage_fraction !== undefined ? ' (coverage ' +
           Math.round(100 * ld.coverage_fraction) + '%, ' + (ld.unseen || 0) + ' unseen)' : ''));
      box.appendChild(lk);
      var ws = (p.look_plan && p.look_plan.workspace) || null;
      if (ws) {
        var c = ws.constants || {};
        var sh = (p.look_decision && p.look_decision.shadow_fraction !== undefined)
          ? '; shadowed by the robot: ' + (100 * p.look_decision.shadow_fraction).toFixed(2) +
            ' % of the inside points' : '';
        var out = ws.outside_points || {};
        box.appendChild(el('div', 'why',
          'workspace: ' + ws.inside + ' swept points inside (graded), ' + ws.outside +
          ' outside' + (ws.outside ? ' (guarded by the model check alone' +
            (out.nearest_body ? ', nearest ' + out.nearest_body : '') + ')' : '') + sh +
          '; height ' + c.LOOK_WORKSPACE_HEIGHT_M + ' m, keep-out ' + c.LOOK_WORKSPACE_KEEPOUT_M +
          ' m, bound a ' + (100 * c.LOOK_ROBOT_SHADOW_MAX_FRACTION).toFixed(0) + ' %. ' +
          (ws.caveat || '')));
      }
      var ex = p.exemption;
      if (ex && (ex.exempt || ex.refused_by)) {
        var bb = ex.bound_b || {};
        var line = 'robot-shadow exemption: ' + ex.exempt + ' of ' + ex.total +
          ' points (' + (100 * ex.fraction).toFixed(2) + ' %, bound a ' +
          (100 * (ex.bound_a ? ex.bound_a.max_fraction : 0)).toFixed(0) +
          ' %) hidden only by the robot\u2019s own bodies' +
          (ex.nearest_body ? ' (nearest: ' + ex.nearest_body + ')' : '') +
          '; ' + (ex.board_points || 0) + ' above the board, ' +
          (ex.off_board_points || 0) + ' off it';
        if (bb.cells_needed && bb.cells_needed.length) {
          line += '; board read ' + bb.board_read_id + ' at step ' + bb.sim_step +
            ' [' + Object.keys(bb.cell_verdicts || {}).map(function (c) {
              return c + ' ' + bb.cell_verdicts[c]; }).join(', ') + ']';
        }
        if (ex.refused_by) { line += ' \u2014 refused by ' + ex.refused_by; }
        box.appendChild(el('div', ex.refused_by ? 'fail' : 'why', line));
      }
      var acts = el('div', 'acts');
      var look = el('button', '', 'Take the look');
      look.disabled = !(rec.state === 'ready' || rec.state === 'stopped');
      look.onclick = function () { post('/recovery/look', {recovery_id: rec.recovery_id, proposal_id: p.id}); };
      var go = el('button', '', 'Confirm and fly this proposal');
      go.disabled = !p.confirm_enabled;
      go.onclick = function () { post('/recovery/confirm', {recovery_id: rec.recovery_id, proposal_id: p.id}); };
      acts.appendChild(look); acts.appendChild(go);
      box.appendChild(acts);
      return box;
    }

    function renderRecovery(rec) {
      var box = el('div', 'rec');
      box.appendChild(el('div', '', 'recovery ' + rec.recovery_id + ' · ' + rec.state +
        (rec.goal ? ' · goal ' + rec.goal : '') +
        (rec.plan_seconds !== null && rec.plan_seconds !== undefined ?
           ' · planned in ' + rec.plan_seconds + ' s' : '')));
      box.appendChild(el('div', 'why', 'trigger: ' + (rec.trigger.code || '') + ' — ' + (rec.trigger.text || '')));
      if (rec.detail) { box.appendChild(el('div', rec.state === 'stopped' || rec.state === 'failed' ? 'fail' : 'pass', rec.detail)); }
      if (rec.phase && (rec.state === 'planning' || rec.state === 'flying' || rec.state === 'looking')) {
        box.appendChild(el('div', 'why', rec.phase));
      }
      (rec.proposals || []).forEach(function (p) { box.appendChild(renderProposal(rec, p)); });
      if (rec.refusal) { box.appendChild(el('div', 'fail', 'no proposal: ' + rec.refusal)); }
      if ((rec.refused || []).length) {
        var r = el('div', 'why', 'refused (' + rec.refused.length + '):');
        box.appendChild(r);
        rec.refused.forEach(function (x) {
          var first = (x.failing_checks || [])[0];
          box.appendChild(el('div', 'why', '  ' + x.candidate + ': ' +
            (x.reason || (first ? ('rule ' + first.rule + ' ' + first.pair + ' — ' + first.detail) : ''))));
        });
      }
      Object.keys(rec.looks || {}).forEach(function (pid) {
        var l = rec.looks[pid];
        (l.images || []).forEach(function (im) {
          box.appendChild(el('div', 'why', 'look ' + pid + ' pose ' + im.pose +
            ': stereo pair at sim_step ' + im.sim_step));
        });
      });
      (rec.flights || []).forEach(function (f) {
        box.appendChild(el('div', f.status === 'moved' ? 'pass' : 'fail',
          'flight of ' + f.proposal_id + ': ' + f.status + (f.stop_reason ? ' (' + f.stop_reason + ')' : '') +
          ' — ' + (f.detail || '') + ' [' + f.seconds + ' s]'));
      });
      if (rec.state === 'stopped') {
        var again = el('button', '', 'Plan again from where the arm is');
        again.onclick = function () {
          post('/recovery/plan', {task_id: rec.task_id, trigger: rec.trigger,
                                  needed_posture: rec.goal, previous_recovery_id: rec.recovery_id});
        };
        box.appendChild(again);
      }
      if (rec.state === 'ready' || rec.state === 'stopped' || rec.state === 'planning' || rec.state === 'flying') {
        var no = el('button', '', rec.state === 'flying' ? 'Stop' : 'Cancel');
        no.onclick = function () { post('/recovery/cancel', {recovery_id: rec.recovery_id}); };
        box.appendChild(no);
      }
      return box;
    }

    function render(d) {
      last = d;
      var any = (d.recoveries || []).length > 0;
      card.hidden = !(any || failedTask());
      document.getElementById('recmode').textContent = d.mode + ' mode' + (d.available ? '' : ' · unavailable');
      renderStart();
      itemsEl.textContent = '';
      (d.recoveries || []).slice(-3).forEach(function (rec) { itemsEl.appendChild(renderRecovery(rec)); });
      noteEl.textContent = (d.available ? '' : (d.why + '. ')) +
        'Each proposal needs its own look and its own confirm. There is no override in normal mode: ' +
        d.override_reason + '.';
    }

    function refresh() {
      fetch('/recovery').then(function (r) { return r.ok ? r.json() : null; })
        .then(function (d) { if (d) { render(d); } }).catch(function () {});
    }
    timer = setInterval(refresh, 1500);
    refresh();
  })();
  </script>
"""

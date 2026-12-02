"""The recovery card of the command page (#213 stage B, #214a): its style, markup
and script, kept out of `camera_server.py`'s big string and inserted into it.

THE MODE SWITCH (#214a): `normal` or `learning`, kept by the SERVER per session
(`POST /recovery/mode`), never in browser storage; disabled off the simulator and
while a motion runs; a change applies from the next proposal.

WHAT THE CARD SHOWS (both modes): the trigger and the goal; the proposal set in
rank order with, for each proposal, what it does, whether its checks passed and
the numbers behind them (the #55 verdict, the REST exemptions it relies on), the
look (poses, coverage, unseen points, the stereo views by `sim_step`) and ITS OWN
confirm button; the refused list with the reason of each; the flight with its
stops and forces.  A confirm button is enabled only for a proposal whose look
proceeded and that has not been confirmed.

IN NORMAL MODE there is no override control, no rating prompt and no learned
edge; the note says so.

IN LEARNING MODE (simulator only) it also shows: the stored strategies' badge;
the OVERRIDE when no proposal passes, with the best failing candidate, each
failing check with its numbers, the predicted contacts and the look's views with
their unseen points; its FIRST confirm (select) and, once the look is taken, the
SECOND confirm, which needs the words "move despite the consequence" typed; the
measured consequences of an override flight; a RATING prompt (good, acceptable,
bad, with a note) after every outcome; and the PROMOTIONS: the candidates waiting
for the owner's approval (who approves is typed in) and every record with its
status, approver and date, with a revoke control.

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
    #recovery .override { background: #3a1f1f; border: 1px solid #8a3b3b;
                          border-radius: 4px; padding: 7px 9px; margin-top: 6px; }
    #recovery .rate, #recovery .promo { background: #1c2b1c; border: 1px solid #3b6b3b;
                                        border-radius: 4px; padding: 6px 9px; margin-top: 6px; }
    #recovery input[type=text] { font-size: .95em; }
    #recovery .modesw button.on { outline: 2px solid #81c784; }
"""

HTML = r"""
    <div class="card" id="recovery" hidden>
      <div class="cardhead">
        <h2>RECOVER THE ARM</h2>
        <span class="badge" id="recmode">normal mode</span>
      </div>
      <div class="acts modesw" id="recmodesw"></div>
      <div class="acts" id="recstart"></div>
      <div id="recitems"></div>
      <div id="recpromo"></div>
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
    var modeEl = document.getElementById('recmodesw');
    var promoEl = document.getElementById('recpromo');
    var last = null, timer = null, learningDoc = null, typing = false;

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

    function rolloutLine(r, label) {
      // #248: the physics rollout of the first legs (in a copy of the simulator)
      if (!r) { return null; }
      var line = (label || 'rollout') + ': ';
      if (!r.available) { line += 'could not run'; }
      else {
        line += (r.refused ? 'REFUSED' : 'passed') + ' (' + r.legs_rolled + '/' +
          r.legs_requested + ' legs, ' + r.sim_s + ' s simulated, ' + r.wall_s + ' s)';
        var sc = (r.start_contacts || []).map(function (c) {
          return c.pair + ' ' + c.start_force_n.toFixed(2) + ' N at the start, ' +
            (c.cleared_at_leg !== null ? 'clear at leg ' + c.cleared_at_leg
                                       : 'still ' + (c.last_force_n || 0).toFixed(2) + ' N'); });
        if (sc.length) { line += ' · start contacts: ' + sc.join('; '); }
        if ((r.object_contacts || []).length) {
          line += ' · touches ' + r.object_contacts.join(', ') + ', moves it up to ' +
            r.max_displacement_mm + ' mm';
        }
        if (r.predicted_flight_stop) {
          line += ' · the flight would stop at leg ' + r.predicted_flight_stop.leg + ' (' +
            r.predicted_flight_stop.reason + ')';
        }
      }
      (r.reasons || []).slice(0, 3).forEach(function (x) { line += ' — ' + x.detail; });
      return el('div', r.refused ? 'fail' : 'pass', line);
    }

    function renderProposal(rec, p) {
      var box = el('div', 'prop' + (p.look_decision && p.look_decision.action === 'refuse'
                                    ? ' refusedlook' : ''));
      var v = (p.checks && p.checks.verdict) || {};
      box.appendChild(el('div', '', '#' + p.rank + '  ' + p.id + '  → ' +
        p.arrival_posture + (p.then && p.then.length ? ', then ' + p.then.join(' ') : '') +
        (p.kind === 'learned' ? '  [learned edge, approved by ' + (p.parameters || {}).approver + ']' :
         (p.stored ? '  [stored strategy]' : ''))));
      box.appendChild(el('div', v.passed ? 'pass' : 'fail',
        'checks: ' + (v.passed ? 'every rule passed' : 'failed') +
        ' (rule version ' + v.retreat_rule_version + ')'));
      var rl = rolloutLine(p.rollout);
      if (rl) { box.appendChild(rl); }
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

    function renderModeSwitch(d) {
      modeEl.textContent = '';
      ['normal', 'learning'].forEach(function (m) {
        var b = el('button', d.mode === m ? 'on' : '', m + ' mode');
        b.disabled = d.mode === m || d.mode_locked ||
          (m === 'learning' && !d.learning_available);
        b.onclick = function () { post('/recovery/mode', {mode: m}); };
        modeEl.appendChild(b);
      });
      var why = d.mode_locked ? 'locked: ' + d.mode_locked_reason :
        (!d.learning_available ? d.learning_unavailable_reason : 'a change applies ' + d.mode_applies);
      modeEl.appendChild(el('span', 'why', why));
    }

    function renderOverride(rec) {
      var o = rec.override;
      var box = el('div', 'override');
      box.appendChild(el('div', 'fail', 'OVERRIDE (learning mode, simulator only): no proposal passes. ' +
        'Best failing candidate: ' + o.id + ' → ' + o.arrival_posture +
        (o.then && o.then.length ? ', then ' + o.then.join(' ') : '') +
        ' (' + o.failing_count + ' failing check(s), worst ' + o.worst_violation_mm + ' mm; failed by ' +
        (o.failed_by || []).join(', ') + ')'));
      var orl = rolloutLine(o.rollout, 'rollout (ranks the choices by objects touched and moved)');
      if (orl) { box.appendChild(orl); }
      (o.failing_checks || []).slice(0, 8).forEach(function (f) {
        var nums = (f.value_m !== null && f.value_m !== undefined && f.allowance_m !== null &&
                    f.allowance_m !== undefined) ? ' (' + (1000 * f.value_m).toFixed(3) +
          ' mm against ' + (1000 * f.allowance_m).toFixed(3) + ' mm, sample ' + f.sample + ')' : '';
        box.appendChild(el('div', 'why', '  rule ' + f.rule + ' ' + (f.pair || '') + nums +
          ' — ' + (f.detail || '')));
      });
      box.appendChild(el('div', 'why', 'predicted contacts: ' + ((o.predicted_contacts || []).map(function (p) {
        return p.bodies.join('/') + (p.predicted_depth_mm !== null && p.predicted_depth_mm !== undefined ?
          ' ' + p.predicted_depth_mm + ' mm' : ''); }).join('; ') || 'none')));
      // #248b (decision D1): what the flight accepts, from where, and its bounds
      var acc = (o.accepted_pairs || []).map(function (a) {
        var w = a.bound_depth_m !== null && a.bound_depth_m !== undefined && a.bound_force_n !== null &&
          a.bound_force_n !== undefined ? ' stops past ' + (1000 * a.bound_depth_m).toFixed(2) + ' mm deep or ' +
          a.bound_force_n.toFixed(2) + ' N' : ' no bound';
        return a.bodies.join('/') + ' (' + a.source + ';' + w + ')'; });
      box.appendChild(el('div', 'why', 'the flight accepts these contacts and stops on any other: ' +
        (acc.join('; ') || 'none') + (o.acceptance ? ' · a rollout-predicted pair is accepted within its rollout depth + ' +
        (1000 * o.acceptance.depth_m).toFixed(1) + ' mm and force x ' + o.acceptance.force_factor : '')));
      // #248b (owner decision E2): a warning, never a bound, when the rollout predicts
      // an object moving more than the drift tolerance
      var bw = o.board_warning || {};
      if (bw.predicted_board_disturbed) {
        box.appendChild(el('div', 'fail', bw.line + ' (more than ' + bw.tolerance_mm +
          ' mm; the choice is still yours to make)'));
      }
      var rcf = (rec.reconfirms || []).slice(-1)[0];
      if (rcf) {
        var np = rcf.new_prediction || {};
        box.appendChild(el('div', 'fail', 'back to the card: the rollout before the flight predicted what you were not shown (' +
          ((np.pairs || []).map(function (p) { return p.join('/'); }).concat(
            (np.objects || []).map(function (x) { return x + ' moved'; })).join('; ')) +
          '). Nothing moved. Read the new prediction above and confirm again.'));
      }
      var ld = o.look_decision || {};
      box.appendChild(el('div', ld.action === 'proceed' ? 'pass' : 'fail', 'look: ' + o.look_state +
        (ld.reason ? ' — ' + ld.reason : '') + (ld.coverage_fraction !== undefined ?
          ' (coverage ' + Math.round(100 * ld.coverage_fraction) + '%, ' + (ld.unseen || 0) +
          ' points unseen)' : '')));
      var lk = (rec.looks || {})[o.id];
      ((lk && lk.poses) || []).forEach(function (p) {
        box.appendChild(el('div', 'why', '  view pose ' + p.pose + ' at sim_step ' + p.sim_step +
          ': ' + p.seen + ' seen, ' + p.unseen + ' unseen'));
      });
      var acts = el('div', 'acts');
      var sel = el('button', '', o.selected ? 'Selected (first confirm given)' :
                                     'Select this override (first confirm)');
      sel.disabled = !!o.selected || rec.state !== 'ready';
      sel.onclick = function () { post('/recovery/override', {recovery_id: rec.recovery_id,
        action: 'select', candidate: o.id}); };
      acts.appendChild(sel);
      if (o.selected) {
        var input = el('input');
        input.type = 'text';
        input.placeholder = 'type: ' + o.second_confirm_text;
        input.onfocus = function () { typing = true; };
        input.onblur = function () { typing = false; };
        var go = el('button', '', 'Move despite the consequence (second confirm)');
        go.disabled = !o.second_confirm_enabled;
        go.onclick = function () { typing = false; post('/recovery/override', {recovery_id: rec.recovery_id,
          action: 'confirm', candidate: o.id, confirm_text: input.value}); };
        acts.appendChild(input); acts.appendChild(go);
      }
      box.appendChild(acts);
      return box;
    }

    function renderRating(rec, tid) {
      var box = el('div', 'rate');
      box.appendChild(el('div', '', 'Rate the outcome of record ' + tid + ' (learning mode):'));
      var note = el('input');
      note.type = 'text';
      note.placeholder = 'optional note';
      note.onfocus = function () { typing = true; };
      note.onblur = function () { typing = false; };
      var acts = el('div', 'acts');
      ['good', 'acceptable', 'bad'].forEach(function (r) {
        var b = el('button', '', r);
        b.onclick = function () { typing = false; post('/recovery/rate', {recovery_id: rec.recovery_id,
          record_id: tid, rating: r, note: note.value}); };
        acts.appendChild(b);
      });
      acts.appendChild(note);
      box.appendChild(acts);
      return box;
    }

    function renderPromotions(doc) {
      promoEl.textContent = '';
      if (!doc) { return; }
      var box = el('div', 'promo');
      box.appendChild(el('div', '', 'PROMOTIONS (K = ' + doc.k + ' clean learning-mode runs plus the ' +
        'owner’s approval; policy ' + doc.policy_version + ')' + (doc.error ? ' — ' + doc.error : '')));
      var learning = doc.mode === 'learning';
      (doc.candidates || []).forEach(function (c) {
        var line = el('div', 'acts');
        line.appendChild(el('span', c.approvable ? 'pass' : 'why', 'candidate ' + c.strategy_id + ' in ' +
          c.context_key + ' (' + c.evidence_trial_ids.length + ' clean)' + (c.why_not ? ' — ' + c.why_not : '')));
        if (learning && c.approvable) {
          var who = el('input'); who.type = 'text'; who.placeholder = 'approver (who)';
          who.onfocus = function () { typing = true; }; who.onblur = function () { typing = false; };
          var ok = el('button', '', 'Approve (owner)');
          ok.onclick = function () { typing = false; post('/recovery/learning/approve',
            {group_id: c.group_id, approver: who.value, approve: true}); };
          line.appendChild(who); line.appendChild(ok);
        }
        box.appendChild(line);
      });
      (doc.records || []).forEach(function (r) {
        var line = el('div', 'acts');
        line.appendChild(el('span', r.status === 'promoted' ? 'pass' : 'why',
          r.record_kind + ' ' + r.strategy_id + ' · ' + r.status + ' · approved by ' + r.approver +
          ' at ' + r.approved_at_utc + ' · evidence ' + (r.evidence_trial_ids || []).join(', ') +
          ((r.status_history || []).length > 1 ? ' · last: ' +
            r.status_history[r.status_history.length - 1].status + ' by ' +
            r.status_history[r.status_history.length - 1].who + ' at ' +
            r.status_history[r.status_history.length - 1].when_utc : '')));
        if (learning && r.status === 'promoted') {
          var who = el('input'); who.type = 'text'; who.placeholder = 'who revokes';
          who.onfocus = function () { typing = true; }; who.onblur = function () { typing = false; };
          var why = el('input'); why.type = 'text'; why.placeholder = 'why';
          why.onfocus = function () { typing = true; }; why.onblur = function () { typing = false; };
          var rv = el('button', '', 'Revoke');
          rv.onclick = function () { typing = false; post('/recovery/learning/revoke',
            {record_id: r.record_id, who: who.value, reason: why.value}); };
          line.appendChild(who); line.appendChild(why); line.appendChild(rv);
        }
        box.appendChild(line);
      });
      promoEl.appendChild(box);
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
      if (rec.mode === 'learning' && rec.override) { box.appendChild(renderOverride(rec)); }
      else if (rec.mode === 'learning' && rec.override_reason && rec.state === 'ready') {
        box.appendChild(el('div', 'why', 'override: ' + rec.override_reason));
      }
      (rec.flights || []).forEach(function (f) {
        box.appendChild(el('div', f.status === 'moved' ? 'pass' : 'fail',
          (f.override ? 'OVERRIDE ' : '') + 'flight of ' + f.proposal_id + ': ' + f.status +
          (f.stop_reason ? ' (' + f.stop_reason + ')' : '') +
          ' — ' + (f.detail || '') + ' [' + f.seconds + ' s]'));
        var frl = rolloutLine(f.rollout, 'rollout before the flight');
        if (frl) { box.appendChild(frl); }
        var c = f.consequences;
        if (c) {
          box.appendChild(el('div', c.board_disturbed ? 'fail' : 'why', 'measured consequences: ' +
            (c.contacts || []).map(function (p) { return p.bodies.join('/') + ' ' + p.steps + ' steps, ' +
              p.max_force_n + ' N, ' + (1000 * p.min_distance_m).toFixed(3) + ' mm' +
              (p.predicted ? ' (predicted)' : ' (NOT predicted)'); }).join('; ') +
            ' · objects moved: ' + Object.keys(c.object_displacement_m || {}).map(function (k) {
              return k + ' ' + (1000 * c.object_displacement_m[k]).toFixed(2) + ' mm'; }).join(', ') +
            ' · board disturbed beyond ' + (1000 * c.drift_tolerance_m) + ' mm: ' +
            (c.board_disturbed ? 'YES' : 'no') + ' · final posture ' + c.final_posture));
        }
      });
      if (rec.mode === 'learning') {
        (rec.rating_needed || []).forEach(function (tid) { box.appendChild(renderRating(rec, tid)); });
        Object.keys(rec.ratings || {}).forEach(function (tid) {
          box.appendChild(el('div', 'why', 'rated ' + rec.ratings[tid].rating + ': ' + tid));
        });
        (rec.demotions || []).forEach(function (dm) {
          box.appendChild(el('div', 'fail', 'demoted ' + dm.record_id + ': ' + dm.why));
        });
      }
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
      card.hidden = !(any || failedTask() || d.learning_available || d.mode === 'learning');
      document.getElementById('recmode').textContent = d.mode + ' mode' + (d.available ? '' : ' · unavailable');
      renderModeSwitch(d);
      renderStart();
      itemsEl.textContent = '';
      (d.recoveries || []).slice(-3).forEach(function (rec) { itemsEl.appendChild(renderRecovery(rec)); });
      renderPromotions(learningDoc);
      noteEl.textContent = (d.available ? '' : (d.why + '. ')) +
        'Each proposal needs its own look and its own confirm. ' +
        (d.mode === 'learning' ? 'Learning mode (simulator only): the override needs two confirms, ' +
           'and every outcome asks for a rating.' :
         'There is no override in normal mode: ' + d.override_reason + '.');
    }

    function refresh() {
      if (typing) { return; }               // do not redraw under the operator's typing
      fetch('/recovery').then(function (r) { return r.ok ? r.json() : null; })
        .then(function (d) { if (d) { render(d); } }).catch(function () {});
    }

    function refreshLearning() {
      fetch('/recovery/learning').then(function (r) { return r.ok ? r.json() : null; })
        .then(function (d) { learningDoc = d; }).catch(function () {});
    }
    setInterval(refreshLearning, 5000);
    refreshLearning();
    timer = setInterval(refresh, 1500);
    refresh();
  })();
  </script>
"""

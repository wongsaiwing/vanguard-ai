// ==UserScript==
// @name         Vanguard Impauldio AI HUD & Auto-Player (FanGuard D)
// @namespace    https://github.com/wongsaiwing/vanguard-ai
// @version      1.1.0
// @description  Real-time Win%, Opponent Hand Belief, Top-3 Plays & Auto-Play for Destined One of Exceedance, Impauldio on fanguard-d.pages.dev
// @match        https://fanguard-d.pages.dev/*
// @grant        none
// ==/UserScript==

(function () {
  'use strict';

  const API_URL = 'http://127.0.0.1:8765';
  let autoPlay = false;
  let busy = false;
  let lastDecision = null;

  const num = (txt, fallback = 0) => {
    if (!txt) return fallback;
    const m = String(txt).replace(/,/g, '').match(/-?\d+/);
    return m ? parseInt(m[0], 10) : fallback;
  };
  const isVisible = (el) => {
    if (!el || el.hidden) return false;
    const st = window.getComputedStyle(el);
    if (!st || st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };

  function scrapeDOM() {
    const matSides = Array.from(document.querySelectorAll('.mat-side[data-player]'));
    const inGame = matSides.length >= 2 && isVisible(matSides[0]);
    if (!inGame) return { in_game: false };

    let mySideEl = matSides[0];
    let oppSideEl = matSides[1];
    if (matSides[1].getBoundingClientRect().top > matSides[0].getBoundingClientRect().top) {
      mySideEl = matSides[1];
      oppSideEl = matSides[0];
    }
    const mySeat = parseInt(mySideEl.getAttribute('data-player') || '0', 10);
    const oppSeat = parseInt(oppSideEl.getAttribute('data-player') || String(1 - mySeat), 10);

    const turnText = (document.querySelector('#turnOwner')?.textContent || '').trim();
    const phaseRaw = (document.querySelector('#phase')?.textContent || '').trim();
    const phaseText = phaseRaw.toLowerCase();
    const fullDockText = (document.querySelector('#phaseDock')?.textContent || (turnText + ' ' + phaseRaw)).trim();
    const turnMatch = fullDockText.match(/turn\s*(\d+)/i);
    const turnNumber = turnMatch ? parseInt(turnMatch[1], 10) : 1;

    let phaseName = phaseText;
    if (phaseName.includes('mulligan')) phaseName = 'mulligan';
    else if (phaseName.includes('rideeffects')) phaseName = 'ride';
    else if (phaseName.includes('ride')) phaseName = 'ride';
    else if (phaseName.includes('main')) phaseName = 'main';
    else if (phaseName.includes('guard')) phaseName = 'guard';
    else if (phaseName.includes('battle')) phaseName = 'battle';
    else if (phaseName.includes('end')) phaseName = 'end';

    let phaseSeat = -1;
    if (/\bP2\b/i.test(phaseRaw)) phaseSeat = 1;
    else if (/\bP1\b/i.test(phaseRaw)) phaseSeat = 0;
    else if (/\bP2\b/i.test(turnText)) phaseSeat = 1;
    else if (/\bP1\b/i.test(turnText)) phaseSeat = 0;

    let turnOwner = mySeat;
    if (phaseSeat >= 0) turnOwner = (phaseName === 'guard') ? (1 - phaseSeat) : phaseSeat;

    const phaseStepsEnabled = Array.from(document.querySelectorAll('#phaseRail button.phase-step[data-phase]'))
      .filter((b) => isVisible(b) && !b.disabled)
      .map((b) => (b.getAttribute('data-phase') || '').toLowerCase());

    const promptEl = document.querySelector('#requiredPrompt');
    const promptTitle = isVisible(promptEl) ? (document.querySelector('#promptTitle')?.textContent || '').trim() : '';
    const promptMessage = isVisible(promptEl) ? (document.querySelector('#promptMessage')?.textContent || '').trim() : '';
    const globalTrigConfirm = Array.from(document.querySelectorAll('button.trigger-confirm')).find(isVisible) || null;

    const scrapePlayer = (sideEl, seat) => {
      const circles = [];
      for (let s = 0; s < 6; s++) {
        const btn = sideEl.querySelector(`button.ring[data-slot="${s}"]`);
        if (!btn) { circles.push({ fg_slot: s, occupied: false }); continue; }
        const img = btn.querySelector('.u-art img');
        const occupied = btn.classList.contains('occupied') || Boolean(img);
        const textAll = btn.textContent || '';
        const grade = num(btn.querySelector('.g-pin')?.textContent, 0);
        const power = num(btn.querySelector('strong.u-power')?.textContent, 0);
        const critM = textAll.match(/★\s*(\d+)/);
        const driveM = textAll.match(/\bD\s*(\d+)/);
        const slotCell = btn.closest('.slot-cell');
        const badgeEl = slotCell ? slotCell.querySelector('.ability-badge') : btn.querySelector('.ability-badge');
        const interceptBtn = (slotCell ? slotCell.querySelector('button[aria-label*="Intercept" i]') : null)
          || btn.querySelector('button[aria-label*="Intercept" i]');
        const trigBtn = (slotCell ? slotCell.querySelector('.trigger-confirm') : null)
          || btn.querySelector('.trigger-confirm');
        const pickFlag = Boolean(btn.querySelector('.pick-flag'));
        let triggerConfirmKind = '';
        if (trigBtn && isVisible(trigBtn)) triggerConfirmKind = trigBtn.getAttribute('data-kind') || 'confirm';
        else if (pickFlag && globalTrigConfirm) triggerConfirmKind = globalTrigConfirm.getAttribute('data-kind') || 'confirm';
        circles.push({
          fg_slot: s,
          occupied,
          fg_id: btn.getAttribute('data-id') || img?.getAttribute('data-id') || '',
          uid: btn.getAttribute('data-uid') || img?.getAttribute('data-uid') || '',
          name: img?.getAttribute('alt') || btn.getAttribute('aria-label') || '',
          grade,
          power,
          crit: critM ? parseInt(critM[1], 10) : 1,
          drive: driveM ? parseInt(driveM[1], 10) : (s === 1 ? (grade >= 3 ? 2 : 1) : 0),
          rested: btn.classList.contains('rest') || /\bREST\b/.test(textAll),
          selected: btn.classList.contains('selected'),
          legal_target: btn.classList.contains('legal-target'),
          effect_target: btn.classList.contains('effect-target'),
          trigger_candidate: btn.classList.contains('trigger-candidate'),
          has_ability: Boolean(badgeEl && isVisible(badgeEl)),
          can_intercept: Boolean(interceptBtn && isVisible(interceptBtn) && !interceptBtn.disabled),
          trigger_confirm_kind: triggerConfirmKind,
        });
      }
      const crestBtn = sideEl.querySelector('button.zone.crest');
      const dmgZone = sideEl.querySelector('button.zone.z-damage, [data-zone="damage"]');
      const dmgCards = dmgZone ? Array.from(dmgZone.querySelectorAll('.fan-card')) : [];
      const deckBtn = sideEl.querySelector('button.zone.z-deck[data-zone="deck"]');
      const deckHint = deckBtn?.querySelector('.deck-hint');
      const orderBtn = sideEl.querySelector('button.zone.z-order[data-zone="orderZone"]');
      const gaugeBtn = sideEl.querySelector('button.gauge-btn[data-zone="gauge:自己改修"], button.gauge-btn[data-zone^="gauge:"]');
      const dropBtn = sideEl.querySelector('button.zone.z-drop[data-zone="drop"]');
      const handTagEl = sideEl.querySelector('.side-tag span.hand-tag b') || sideEl.querySelector('.side-tag span.hand-tag');

      return {
        seat,
        circles,
        energy: crestBtn ? num(crestBtn.querySelector('.crest-card > b')?.textContent, 0) : 0,
        crest_active: Boolean(crestBtn && (crestBtn.getAttribute('data-energy') === '1' || crestBtn.classList.contains('on'))),
        energy_draw_ready: Boolean(crestBtn && !crestBtn.disabled && crestBtn.classList.contains('ready')),
        damage_fg_ids: dmgCards.map((fc) => fc.getAttribute('data-id') || ''),
        damage_face_up: dmgCards.map((fc) => !fc.querySelector('.zc.cb')),
        damage_pick_uids: dmgCards.filter((fc) => fc.classList.contains('pick-target')).map((fc) => fc.getAttribute('data-pick') || '').filter(Boolean),
        soul_count: num(sideEl.querySelector('button.soul-btn b')?.textContent, 0),
        deck_count: num(deckBtn?.querySelector('i.zcount')?.textContent, 40),
        ride_deck_count: num(sideEl.querySelector('button.zone.z-ride i.zcount')?.textContent, 0),
        drop_count: num(dropBtn?.querySelector('i.zcount')?.textContent || dropBtn?.getAttribute('aria-label'), 0),
        drop_fg_ids: dropBtn ? Array.from(dropBtn.querySelectorAll('[data-id]')).map((e) => e.getAttribute('data-id') || '').filter(Boolean) : [],
        bind_count: num(sideEl.querySelector('button.zone.z-bind i.zcount')?.textContent, 0),
        hand_count: handTagEl ? num(handTagEl.textContent || handTagEl.getAttribute('aria-label'), 5) : 5,
        xceed_active: Boolean(orderBtn && (/X-ceed/i.test(orderBtn.innerHTML || '') || orderBtn.querySelector('[data-id="DZ-BT04/T02"]'))),
        automod_gauge_count: num(gaugeBtn?.querySelector('b')?.textContent || gaugeBtn?.getAttribute('aria-label'), 0),
        automod_gauge_fg_ids: [],
        deck_click_needed: Boolean(deckBtn && isVisible(deckBtn) && (deckBtn.classList.contains('check-ready') || (deckHint && isVisible(deckHint)) || /\bCLICK\b/i.test(deckBtn.textContent || ''))),
      };
    };

    const myPlayer = scrapePlayer(mySideEl, mySeat);
    const oppPlayer = scrapePlayer(oppSideEl, oppSeat);
    const hand = Array.from(document.querySelectorAll('#hand button.mini-card')).map((b, idx) => {
      const label = b.getAttribute('aria-label') || b.querySelector('img')?.getAttribute('alt') || b.textContent || '';
      const gm = label.match(/\bgrade\s*(\d)\b/i) || label.match(/\bG(\d)\b/i);
      return {
        index: idx,
        uid: b.getAttribute('data-card') || '',
        fg_id: b.getAttribute('data-id') || '',
        name: label.replace(/\s*\bgrade\s*\d\b.*$/i, '').replace(/\s*\(.*?\)\s*/g, '').trim(),
        grade: gm ? parseInt(gm[1], 10) : 0,
        selected: b.getAttribute('aria-pressed') === 'true' || b.classList.contains('selected'),
        playable: !b.disabled,
        effect_target: b.classList.contains('effect-target') || b.classList.contains('pick-target'),
      };
    });
    myPlayer.hand_count = hand.length;

    const gcEl = document.querySelector('[aria-label="Guardian circle"]');
    const shM = (gcEl?.textContent || '').match(/SH\s*([\d,]+)/i);

    const openDialog = Array.from(document.querySelectorAll('dialog[open]')).find(isVisible) || null;
    let dialogKind = '', dialogTitle = '', dialogMessage = '', dialogOptions = [];
    let dialogHasConfirm = false, dialogConfirmEnabled = false, dialogHasDecline = false, dialogHasNone = false;
    if (openDialog) {
      dialogTitle = (openDialog.querySelector('#battleChoiceTitle, #choiceTitle, h2, h3')?.textContent || '').trim();
      dialogMessage = (openDialog.querySelector('#choiceHint, #battleChoiceText, #choiceMessage, p')?.textContent || '').trim();
      const cb = openDialog.querySelector('#choiceConfirm');
      dialogHasConfirm = isVisible(cb); dialogConfirmEnabled = dialogHasConfirm && !cb.disabled;
      const db = openDialog.querySelector('#choiceDecline');
      dialogHasDecline = isVisible(db) && !db.disabled;
      const nb = openDialog.querySelector('#choiceNone');
      dialogHasNone = isVisible(nb) && !nb.disabled;
      const bOpts = Array.from(openDialog.querySelectorAll('#battleChoiceOptions button')).filter(isVisible);
      const cOpts = Array.from(openDialog.querySelectorAll('#choiceOptions button.choice-opt')).filter(isVisible);
      if (bOpts.length) {
        dialogKind = bOpts.some((b) => b.getAttribute('value') === 'energy') ? 'eb7' : 'boost';
        dialogOptions = bOpts.map((b) => ({ value: b.getAttribute('value') || '', label: b.textContent.trim(), fg_id: '', selected: false, disabled: b.disabled }));
      } else if (cOpts.length) {
        dialogKind = cOpts.some((b) => b.getAttribute('data-choice') === 'yes') ? 'choice_yes_no' : 'choice_pick';
        dialogOptions = cOpts.map((b) => ({
          value: b.getAttribute('data-choice') || b.getAttribute('value') || '',
          label: (b.getAttribute('aria-label') || b.querySelector('img')?.getAttribute('alt') || b.textContent || '').trim(),
          fg_id: b.getAttribute('data-id') || b.getAttribute('data-detail-card') || '',
          selected: b.classList.contains('selected') || b.getAttribute('aria-pressed') === 'true',
          disabled: b.disabled,
        }));
      }
    }

    const abilityMenu = document.querySelector('.ability-menu[role="menu"], .ability-menu');
    const abilityMenuOpen = isVisible(abilityMenu);
    const abilityItems = abilityMenuOpen
      ? Array.from(abilityMenu.querySelectorAll('button.ability-item')).filter((b) => isVisible(b) && !b.disabled).map((b) => ({
          id: b.getAttribute('data-unit-ability') || '',
          slot: b.getAttribute('data-unit-slot') || '',
          label: ((b.textContent || '') + ' ' + (b.getAttribute('data-tip') || '')).trim(),
        }))
      : [];

    const rideBtns = Array.from(document.querySelectorAll('button.ride-go')).filter(isVisible);

    return {
      in_game: true,
      game_over: false,
      my_seat: mySeat,
      turn_number: turnNumber,
      turn_owner: turnOwner,
      phase_name: phaseName,
      prompt_title: promptTitle,
      prompt_message: promptMessage,
      my_player: myPlayer,
      opp_player: oppPlayer,
      hand,
      mulligan_go_visible: isVisible(document.querySelector('button.mulligan-go[data-mulligan-go]')),
      ride_go_visible: rideBtns.length > 0,
      ride_go_enabled: rideBtns.some((b) => !b.disabled),
      hand_order_go_visible: isVisible(document.querySelector('span.hand-go-btn[data-hand-order-go], [data-hand-order-go]')),
      guard_ok_visible: isVisible(document.querySelector('button.guard-ok[data-resolve]')),
      guard_shield: shM ? num(shM[1], 0) : 0,
      phase_steps_enabled: phaseStepsEnabled,
      dialog_open: Boolean(openDialog),
      dialog_title: dialogTitle,
      dialog_message: dialogMessage,
      dialog_kind: dialogKind,
      dialog_options: dialogOptions,
      dialog_has_confirm: dialogHasConfirm,
      dialog_confirm_enabled: dialogConfirmEnabled,
      dialog_has_decline: dialogHasDecline,
      dialog_has_none: dialogHasNone,
      ability_menu_open: abilityMenuOpen,
      ability_items: abilityItems,
    };
  }

  function clickHand(uid, idx) {
    const el = (uid && document.querySelector(`#hand button.mini-card[data-card="${uid}"]`))
      || document.querySelectorAll('#hand button.mini-card')[idx];
    if (el) el.click();
  }

  function ensureHandSelected(snap, uid, idx) {
    const hc = (snap.hand || []).find((h) => (uid ? h.uid === uid : h.index === idx));
    if (!hc || !hc.selected) clickHand(uid, idx);
  }

  function executeCommand(snap, dec) {
    const cmd = dec.command;
    const p = dec.params || {};
    if (cmd === 'click_deck') {
      (document.querySelector(`.mat-side[data-player="${p.seat ?? snap.my_seat}"] button.zone.z-deck`) || document.querySelector('button.zone.z-deck.check-ready'))?.click();
    } else if (cmd === 'pick_cb') {
      (document.querySelector(`.z-damage .fan-card.pick-target[data-pick="${p.uid}"]`) || document.querySelector('.z-damage .fan-card.pick-target'))?.click();
    } else if (cmd === 'pick_hand_effect_target' || cmd === 'mulligan_toggle') {
      clickHand(p.uid, p.index);
    } else if (cmd === 'mulligan_confirm') {
      document.querySelector('button.mulligan-go[data-mulligan-go]')?.click();
    } else if (cmd === 'ride_deck') {
      ensureHandSelected(snap, p.uid, p.index);
      setTimeout(() => {
        const btns = Array.from(document.querySelectorAll('button.ride-go')).filter(isVisible);
        const target = btns.length >= 2 ? (btns.find((b) => /ride deck|discard/i.test(b.getAttribute('aria-label') || b.textContent || '')) || btns[btns.length - 1]) : btns[0];
        target?.click();
      }, 180);
    } else if (cmd === 'ride_hand') {
      ensureHandSelected(snap, p.uid, p.index);
      setTimeout(() => document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.ring.vg`)?.click(), 180);
    } else if (cmd === 'call') {
      ensureHandSelected(snap, p.uid, p.index);
      setTimeout(() => document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.ring[data-slot="${p.fg_slot}"]`)?.click(), 180);
    } else if (cmd === 'play_order') {
      ensureHandSelected(snap, p.uid, p.index);
      setTimeout(() => {
        (document.querySelector('span.hand-go-btn[data-hand-order-go], [data-hand-order-go]') || document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.zone.z-order`))?.click();
      }, 180);
    } else if (cmd === 'energy_draw') {
      document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.zone.crest.ready`)?.click();
    } else if (cmd === 'unit_act') {
      const ring = document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.ring[data-slot="${p.fg_slot}"]`);
      const badge = ring?.closest('.slot-cell')?.querySelector('.ability-badge');
      (badge || ring)?.click();
    } else if (cmd === 'click_ability_item') {
      document.querySelector(`.ability-menu button.ability-item[data-unit-ability="${p.ability_id}"]`)?.click();
    } else if (cmd === 'attack') {
      document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.ring[data-slot="${p.attacker_fg_slot}"]`)?.click();
      setTimeout(() => document.querySelector(`.mat-side[data-player="${1 - snap.my_seat}"] button.ring[data-slot="${p.target_fg_slot}"]`)?.click(), 200);
    } else if (cmd === 'intercept') {
      const ring = document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.ring[data-slot="${p.fg_slot}"]`);
      ring?.closest('.slot-cell')?.querySelector('button[aria-label*="Intercept" i]')?.click();
    } else if (cmd === 'guard_hand') {
      ensureHandSelected(snap, p.uid, p.index);
      setTimeout(() => {
        if (p.is_blitz) {
          document.querySelector('span.hand-go-btn[data-hand-order-go], [data-hand-order-go]')?.click();
        } else {
          document.querySelector('[aria-label="Guardian circle"] .g-ring, [aria-label="Guardian circle"]')?.click();
        }
      }, 180);
    } else if (cmd === 'guard_ok') {
      document.querySelector('button.guard-ok[data-resolve]')?.click();
    } else if (cmd === 'advance_phase') {
      document.querySelector(`#phaseRail button.phase-step[data-phase="${p.phase}"]`)?.click();
    } else if (cmd === 'trigger_confirm') {
      (document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.ring[data-slot="${p.fg_slot}"] .trigger-confirm`) || Array.from(document.querySelectorAll('button.trigger-confirm')).find(isVisible))?.click();
    } else if (cmd === 'trigger_assign') {
      const ring = document.querySelector(`.mat-side[data-player="${snap.my_seat}"] button.ring[data-slot="${p.fg_slot}"]`);
      ring?.click();
      setTimeout(() => Array.from(document.querySelectorAll('button.trigger-confirm')).find(isVisible)?.click(), 200);
    } else if (cmd === 'pick_effect_target') {
      document.querySelector(`.mat-side[data-player="${p.seat}"] button.ring[data-slot="${p.fg_slot}"]`)?.click();
    } else if (cmd === 'dialog_click') {
      const dlg = Array.from(document.querySelectorAll('dialog[open]')).pop();
      (dlg?.querySelector(`button[value="${p.value}"], button[data-choice="${p.value}"]`) || dlg?.querySelector('button'))?.click();
    } else if (cmd === 'dialog_yes_no') {
      const dlg = Array.from(document.querySelectorAll('dialog[open]')).pop();
      if (p.accept) dlg?.querySelector('#choiceOptions button.choice-opt[data-choice="yes"]')?.click();
      else dlg?.querySelector('#choiceDecline')?.click();
    } else if (cmd === 'dialog_pick_card') {
      const dlg = Array.from(document.querySelectorAll('dialog[open]')).pop();
      dlg?.querySelector(`#choiceOptions button.choice-opt[data-choice="${p.value}"]`)?.click();
      if (p.confirm) setTimeout(() => dlg?.querySelector('#choiceConfirm')?.click(), 160);
    } else if (cmd === 'dialog_confirm') {
      Array.from(document.querySelectorAll('dialog[open]')).pop()?.querySelector('#choiceConfirm')?.click();
    } else if (cmd === 'dialog_none') {
      Array.from(document.querySelectorAll('dialog[open]')).pop()?.querySelector('#choiceNone')?.click();
    } else if (cmd === 'dialog_decline') {
      Array.from(document.querySelectorAll('dialog[open]')).pop()?.querySelector('#choiceDecline')?.click();
    }
  }

  function createHUD() {
    const el = document.createElement('div');
    el.id = 'vanguard-impauldio-hud';
    el.style.cssText = [
      'position:fixed', 'top:12px', 'right:12px', 'z-index:999999', 'width:310px',
      'background:rgba(15,23,42,0.94)', 'color:#f8fafc', 'border:1px solid #38bdf8',
      'border-radius:12px', 'padding:12px 14px', 'font-family:system-ui,-apple-system,sans-serif',
      'font-size:12px', 'box-shadow:0 8px 28px rgba(0,0,0,0.55)', 'backdrop-filter:blur(8px)'
    ].join(';');
    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong style="color:#38bdf8;font-size:13px;">🤖 Impauldio AI Coach</strong>
        <span id="vg-ai-win" style="background:#0284c7;padding:2px 7px;border-radius:99px;font-weight:700;">--%</span>
      </div>
      <div id="vg-ai-move" style="color:#e2e8f0;margin-bottom:6px;font-weight:600;">連線本地 AI 伺服器 (${API_URL})...</div>
      <div id="vg-ai-top" style="color:#94a3b8;font-size:11px;margin-bottom:6px;"></div>
      <div id="vg-ai-belief" style="color:#cbd5e1;font-size:11px;border-top:1px solid rgba(148,163,184,0.25);padding-top:5px;margin-bottom:8px;"></div>
      <div style="display:flex;gap:6px;">
        <button id="vg-ai-auto" style="flex:1;padding:6px;border:none;border-radius:6px;background:#334155;color:#fff;cursor:pointer;font-weight:600;">自動代打: OFF</button>
        <button id="vg-ai-step" style="flex:1;padding:6px;border:none;border-radius:6px;background:#0ea5e9;color:#fff;cursor:pointer;font-weight:600;">執行 AI 推薦 1 步</button>
      </div>
    `;
    document.body.appendChild(el);
    document.getElementById('vg-ai-auto').addEventListener('click', () => {
      autoPlay = !autoPlay;
      const b = document.getElementById('vg-ai-auto');
      b.textContent = autoPlay ? '自動代打: ON' : '自動代打: OFF';
      b.style.background = autoPlay ? '#16a34a' : '#334155';
    });
    document.getElementById('vg-ai-step').addEventListener('click', () => {
      if (lastDecision && lastDecision.snap && lastDecision.dec.command !== 'wait') {
        executeCommand(lastDecision.snap, lastDecision.dec);
      }
    });
  }

  async function tick() {
    if (busy) return;
    busy = true;
    try {
      const snap = scrapeDOM();
      const resp = await fetch(`${API_URL}/decide`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(snap),
      });
      const dec = await resp.json();
      lastDecision = { snap, dec };

      document.getElementById('vg-ai-win').textContent = `${((dec.win_prob ?? 0.5) * 100).toFixed(1)}%`;
      document.getElementById('vg-ai-move').textContent = dec.description || dec.command;
      const topHtml = (dec.top_actions || [])
        .map((a, i) => `${i + 1}. ${a.label} (${(a.prob * 100).toFixed(0)}%)`)
        .join('<br>');
      document.getElementById('vg-ai-top').innerHTML = topHtml;

      const b = dec.belief_summary || {};
      document.getElementById('vg-ai-belief').textContent =
        b.opp_est_sentinels !== undefined
          ? `對手推測：PG≈${b.opp_est_sentinels.toFixed(1)} | 盾≈${Math.round(b.opp_est_hand_shield).toLocaleString()} | PR≈${b.opp_est_persona_rides.toFixed(1)} | OT活:${(b.opp_overtrigger_live_prob * 100).toFixed(0)}%`
          : '等待對戰資料...';

      if (autoPlay && dec.command && dec.command !== 'wait' && dec.command !== 'game_over') {
        executeCommand(snap, dec);
      }
    } catch (err) {
      document.getElementById('vg-ai-move').textContent = `未連線至本地伺服器（請執行 vanguard-fanguard-server）`;
    } finally {
      busy = false;
    }
  }

  createHUD();
  setInterval(tick, 650);
})();

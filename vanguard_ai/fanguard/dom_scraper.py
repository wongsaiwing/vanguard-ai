"""Shared verified DOM scraper JavaScript for https://fanguard-d.pages.dev/ (FANGUARD · D Fight Simulator)."""

from __future__ import annotations

# Verified live against https://fanguard-d.pages.dev/ (v1.0.92+) including exact Impauldio DZ-SS23 Solo match.
# Pure semantic DOM inspection — zero OCR, zero canvas scraping.
SCRAPE_FANGUARD_DOM_JS: str = r"""
() => {
  const num = (txt, fallback = 0) => {
    if (!txt) return fallback;
    const m = String(txt).replace(/,/g, '').match(/-?\d+/);
    return m ? parseInt(m[0], 10) : fallback;
  };
  const isVisible = (el) => {
    if (!el) return false;
    if (el.hidden) return false;
    const st = window.getComputedStyle(el);
    if (!st || st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };

  const matSides = Array.from(document.querySelectorAll('.mat-side[data-player]'));
  const inGame = matSides.length >= 2 && isVisible(matSides[0]);
  if (!inGame) {
    return { in_game: false };
  }

  // Bottom side is always the currently viewed / acting perspective (`my_seat`)
  let mySideEl = matSides[0];
  let oppSideEl = matSides[1];
  if (matSides[1].getBoundingClientRect().top > matSides[0].getBoundingClientRect().top) {
    mySideEl = matSides[1];
    oppSideEl = matSides[0];
  }
  const mySeat = parseInt(mySideEl.getAttribute('data-player') || '0', 10);
  const oppSeat = parseInt(oppSideEl.getAttribute('data-player') || String(1 - mySeat), 10);

  // Turn & phase dock (verified: #turnOwner = "TURN 1" / "P1 choosing an effect", #phase = "P1 · MAIN" / "P2 · GUARD")
  const turnText = (document.querySelector('#turnOwner')?.textContent || '').trim();
  const phaseRaw = (document.querySelector('#phase')?.textContent || '').trim();
  const phaseText = phaseRaw.toLowerCase();
  const fullDockText = (document.querySelector('#phaseDock')?.textContent || (turnText + ' ' + phaseRaw)).trim();
  const turnMatch = fullDockText.match(/turn\s*(\d+)/i);
  const turnNumber = turnMatch ? parseInt(turnMatch[1], 10) : 1;

  let phaseName = phaseText;
  if (!phaseName) {
    const activeStep = document.querySelector('#phaseRail button.phase-step.active, #phaseRail button.phase-step[aria-current="step"]');
    if (activeStep) phaseName = (activeStep.getAttribute('data-phase') || '').toLowerCase();
  }
  if (phaseName.includes('mulligan')) phaseName = 'mulligan';
  else if (phaseName.includes('rideeffects')) phaseName = 'rideeffects';
  else if (phaseName.includes('ride')) phaseName = 'ride';
  else if (phaseName.includes('main')) phaseName = 'main';
  else if (phaseName.includes('guard')) phaseName = 'guard';
  else if (phaseName.includes('battle')) phaseName = 'battle';
  else if (phaseName.includes('end')) phaseName = 'end';

  // Parse active seat from #phase ("P1 · MAIN", "P2 · GUARD") or #turnOwner
  let phaseSeat = -1;
  if (/\bP2\b/i.test(phaseRaw)) phaseSeat = 1;
  else if (/\bP1\b/i.test(phaseRaw)) phaseSeat = 0;
  else if (/\bP2\b/i.test(turnText)) phaseSeat = 1;
  else if (/\bP1\b/i.test(turnText)) phaseSeat = 0;

  // During GUARD, #phase shows the DEFENDING seat ("P2 · GUARD"), so the turn owner is the other player!
  let turnOwner = mySeat;
  if (phaseSeat >= 0) {
    turnOwner = (phaseName === 'guard') ? (1 - phaseSeat) : phaseSeat;
  }

  const phaseStepsEnabled = Array.from(document.querySelectorAll('#phaseRail button.phase-step[data-phase]'))
    .filter((b) => isVisible(b) && !b.disabled)
    .map((b) => (b.getAttribute('data-phase') || '').toLowerCase());

  // Prompt bar
  const promptEl = document.querySelector('#requiredPrompt');
  const promptTitle = isVisible(promptEl) ? (document.querySelector('#promptTitle')?.textContent || '').trim() : '';
  const promptMessage = isVisible(promptEl) ? (document.querySelector('#promptMessage')?.textContent || '').trim() : '';
  const promptDeclineVisible = isVisible(document.querySelector('#requiredPrompt button[data-action="declineEffect"]'));

  // Game over check
  const winnerBanner = document.querySelector('.game-over, .result-modal, #resultModal, dialog[open] .winner');
  const gameOver = Boolean(winnerBanner && isVisible(winnerBanner)) || /wins!|victory|winner/i.test(promptTitle + ' ' + promptMessage);
  const winnerText = winnerBanner ? (winnerBanner.textContent || '').trim() : (gameOver ? (promptTitle + ' ' + promptMessage).trim() : '');

  // Global visible trigger-confirm button (some FanGuard builds render .trigger-confirm inside the ring or floating)
  const globalTrigConfirm = Array.from(document.querySelectorAll('button.trigger-confirm')).find(isVisible) || null;

  const scrapePlayer = (sideEl, seat) => {
    const circles = [];
    for (let s = 0; s < 6; s++) {
      const btn = sideEl.querySelector(`button.ring[data-seat="${seat}"][data-slot="${s}"]`)
        || sideEl.querySelector(`button.ring[data-slot="${s}"]`);
      if (!btn) {
        circles.push({ fg_slot: s, occupied: false });
        continue;
      }
      const occupied = btn.classList.contains('occupied') || Boolean(btn.querySelector('.u-art img'));
      const img = btn.querySelector('.u-art img');
      const fgId = btn.getAttribute('data-id') || img?.getAttribute('data-id') || '';
      const uid = btn.getAttribute('data-uid') || img?.getAttribute('data-uid') || '';
      const name = img?.getAttribute('alt') || btn.getAttribute('aria-label') || '';
      const grade = num(btn.querySelector('.g-pin')?.textContent, 0);
      const power = num(btn.querySelector('strong.u-power')?.textContent, 0);
      const textAll = btn.textContent || '';
      const critMatch = textAll.match(/★\s*(\d+)/);
      const driveMatch = textAll.match(/\bD\s*(\d+)/);
      const crit = critMatch ? parseInt(critMatch[1], 10) : 1;
      const drive = driveMatch ? parseInt(driveMatch[1], 10) : (s === 1 ? (grade >= 3 ? 2 : 1) : 0);
      const rested = btn.classList.contains('rest') || /\bREST\b/.test(textAll);
      const selected = btn.classList.contains('selected');
      const legalTarget = btn.classList.contains('legal-target');
      const effectTarget = btn.classList.contains('effect-target');
      const triggerCandidate = btn.classList.contains('trigger-candidate');
      const pickFlag = Boolean(btn.querySelector('.pick-flag'));
      // Verified live: .ability-badge is a SIBLING of button.ring inside .slot-cell!
      const slotCell = btn.closest('.slot-cell');
      const badgeEl = slotCell ? slotCell.querySelector('.ability-badge') : btn.querySelector('.ability-badge');
      const hasAbility = Boolean(badgeEl && isVisible(badgeEl));
      const interceptBtn = (slotCell ? slotCell.querySelector('button[aria-label*="Intercept" i]') : null)
        || btn.querySelector('button[aria-label*="Intercept" i]');
      const canIntercept = Boolean(interceptBtn && isVisible(interceptBtn) && !interceptBtn.disabled);
      const trigBtn = (slotCell ? slotCell.querySelector('.trigger-confirm') : null)
        || btn.querySelector('.trigger-confirm');
      let triggerConfirmKind = '';
      if (trigBtn && isVisible(trigBtn)) {
        triggerConfirmKind = trigBtn.getAttribute('data-kind') || 'confirm';
      } else if (pickFlag && globalTrigConfirm) {
        triggerConfirmKind = globalTrigConfirm.getAttribute('data-kind') || 'confirm';
      }
      circles.push({
        fg_slot: s,
        occupied,
        fg_id: fgId,
        uid,
        name,
        grade,
        power,
        crit,
        drive,
        rested,
        selected,
        legal_target: legalTarget,
        effect_target: effectTarget,
        trigger_candidate: triggerCandidate,
        has_ability: hasAbility,
        can_intercept: canIntercept,
        trigger_confirm_kind: triggerConfirmKind,
      });
    }

    // Energy Crest (verified: numeric energy count is in .crest-card > b; ready class enables EB7 draw)
    const crestBtn = sideEl.querySelector('button.zone.crest');
    const crestActive = Boolean(crestBtn && (crestBtn.getAttribute('data-energy') === '1' || crestBtn.classList.contains('on')));
    const energy = crestBtn ? num(crestBtn.querySelector('.crest-card > b')?.textContent, crestBtn.querySelectorAll('.pips > i.filled').length) : 0;
    const energyDrawReady = Boolean(crestBtn && !crestBtn.disabled && crestBtn.classList.contains('ready'));

    // Damage Zone (img.zc = face-up, span.zc.cb = face-down!)
    const dmgZone = sideEl.querySelector('button.zone.z-damage, [data-zone="damage"]');
    const dmgCards = dmgZone ? Array.from(dmgZone.querySelectorAll('.fan-card')) : [];
    const damageFgIds = [];
    const damageFaceUp = [];
    const damagePickUids = [];
    for (const fc of dmgCards) {
      damageFgIds.push(fc.getAttribute('data-id') || '');
      const isDown = Boolean(fc.querySelector('.zc.cb'));
      damageFaceUp.push(!isDown);
      if (fc.classList.contains('pick-target')) {
        const puid = fc.getAttribute('data-pick') || fc.querySelector('[data-uid]')?.getAttribute('data-uid') || '';
        if (puid) damagePickUids.push(puid);
      }
    }

    // Soul, Deck, Ride Deck, Drop, Bind
    const soulBtn = sideEl.querySelector('button.soul-btn[data-zone="soul"]');
    const soulCount = soulBtn ? num(soulBtn.querySelector('b')?.textContent || soulBtn.textContent, 0) : 0;

    const deckBtn = sideEl.querySelector('button.zone.z-deck[data-zone="deck"]');
    const deckCount = deckBtn ? num(deckBtn.querySelector('i.zcount')?.textContent, 40) : 40;
    const deckHint = deckBtn?.querySelector('.deck-hint');
    const deckClickNeeded = Boolean(
      deckBtn && isVisible(deckBtn) && (
        deckBtn.classList.contains('check-ready') ||
        (deckHint && isVisible(deckHint)) ||
        /\bCLICK\b/i.test(deckBtn.textContent || '') ||
        deckBtn.classList.contains('legal-target') ||
        deckBtn.classList.contains('effect-target')
      )
    );

    const rideBtn = sideEl.querySelector('button.zone.z-ride[data-zone="ride"]');
    const rideDeckCount = rideBtn ? num(rideBtn.querySelector('i.zcount')?.textContent, 0) : 0;

    const dropBtn = sideEl.querySelector('button.zone.z-drop[data-zone="drop"]');
    const dropCount = dropBtn ? num(dropBtn.querySelector('i.zcount')?.textContent || dropBtn.getAttribute('aria-label'), 0) : 0;
    const dropFgIds = dropBtn
      ? Array.from(dropBtn.querySelectorAll('[data-id]')).map((el) => el.getAttribute('data-id') || '').filter(Boolean)
      : [];

    const bindBtn = sideEl.querySelector('button.zone.z-bind[data-zone="removed"]');
    const bindCount = bindBtn ? num(bindBtn.querySelector('i.zcount')?.textContent || bindBtn.getAttribute('aria-label'), 0) : 0;

    // Order Zone (SYSTEM CODE: X-ceed = DZ-BT04/T02) & AutoMOD Gauge (verified data-zone="gauge:自己改修")
    const orderBtn = sideEl.querySelector('button.zone.z-order[data-zone="orderZone"]');
    const xceedActive = Boolean(
      orderBtn && (
        orderBtn.querySelector('[data-id="DZ-BT04/T02"]') ||
        /X-ceed/i.test(orderBtn.innerHTML || '')
      )
    );
    const gaugeBtn = sideEl.querySelector('button.gauge-btn[data-zone="gauge:自己改修"], button.gauge-btn[data-zone^="gauge:"]');
    const automodGaugeCount = gaugeBtn ? num(gaugeBtn.querySelector('b')?.textContent || gaugeBtn.getAttribute('aria-label'), 0) : 0;

    // Verified Opponent Hand Count selector: .side-tag span.hand-tag b
    const handTagEl = sideEl.querySelector('.side-tag span.hand-tag b')
      || sideEl.querySelector('.side-tag span.hand-tag')
      || sideEl.querySelector('.opp-hand, .hand-count, [data-zone="hand"]');
    const handCount = handTagEl ? num(handTagEl.textContent || handTagEl.getAttribute('aria-label'), 5) : 5;

    return {
      seat,
      circles,
      energy,
      crest_active: crestActive,
      energy_draw_ready: energyDrawReady,
      damage_fg_ids: damageFgIds,
      damage_face_up: damageFaceUp,
      damage_pick_uids: damagePickUids,
      soul_count: soulCount,
      deck_count: deckCount,
      ride_deck_count: rideDeckCount,
      drop_count: dropCount,
      drop_fg_ids: dropFgIds,
      bind_count: bindCount,
      hand_count: handCount,
      xceed_active: xceedActive,
      automod_gauge_count: automodGaugeCount,
      automod_gauge_fg_ids: [],
      deck_click_needed: deckClickNeeded,
    };
  };

  const myPlayer = scrapePlayer(mySideEl, mySeat);
  const oppPlayer = scrapePlayer(oppSideEl, oppSeat);

  // Own Hand (#hand button.mini-card)
  const handBtns = Array.from(document.querySelectorAll('#hand button.mini-card'));
  const hand = handBtns.map((b, idx) => {
    const label = b.getAttribute('aria-label') || b.querySelector('img')?.getAttribute('alt') || b.textContent || '';
    const gMatch = label.match(/\bgrade\s*(\d)\b/i)
      || label.match(/\bG(\d)\b/i)
      || (b.querySelector('.g-pin')?.textContent || '').match(/(\d)/);
    return {
      index: idx,
      uid: b.getAttribute('data-card') || '',
      fg_id: b.getAttribute('data-id') || '',
      name: label.replace(/\s*\bgrade\s*\d\b.*$/i, '').replace(/\s*\(.*?\)\s*/g, '').trim(),
      grade: gMatch ? parseInt(gMatch[1], 10) : 0,
      selected: b.getAttribute('aria-pressed') === 'true' || b.classList.contains('selected'),
      playable: !b.disabled,
      effect_target: b.classList.contains('effect-target') || b.classList.contains('pick-target'),
    };
  });
  myPlayer.hand_count = hand.length;

  // Mulligan / Ride / Guard / Order-Go buttons
  const mulliganBtn = document.querySelector('button.mulligan-go[data-mulligan-go]');
  const mulliganGoVisible = isVisible(mulliganBtn) && !mulliganBtn.disabled;

  const rideBtns = Array.from(document.querySelectorAll('button.ride-go')).filter(isVisible);
  const rideGoVisible = rideBtns.length > 0;
  const rideGoEnabled = rideBtns.some((b) => !b.disabled);

  const handOrderGoVisible = isVisible(document.querySelector('span.hand-go-btn[data-hand-order-go], [data-hand-order-go]'));

  const guardOkBtn = document.querySelector('button.guard-ok[data-resolve]');
  const guardOkVisible = isVisible(guardOkBtn) && !guardOkBtn.disabled;

  const gcEl = document.querySelector('[aria-label="Guardian circle"]');
  const gcText = gcEl ? (gcEl.textContent || '') : '';
  const shMatch = gcText.match(/SH\s*([\d,]+)/i);
  const guardShield = shMatch ? num(shMatch[1], 0) : 0;
  const guardianCount = gcEl ? gcEl.querySelectorAll('button.guardian-card, .guardian-cards > *').length : 0;

  // Infer attacker & target circle during Guard / Battle if highlighted
  let attackerFgSlot = -1;
  let targetFgSlot = -1;
  const atkSide = (turnOwner === mySeat) ? myPlayer : oppPlayer;
  const defSide = (turnOwner === mySeat) ? oppPlayer : myPlayer;
  for (const c of atkSide.circles) {
    if (c.selected && c.occupied) attackerFgSlot = c.fg_slot;
  }
  for (const c of defSide.circles) {
    if ((c.selected || c.legal_target) && c.occupied) targetFgSlot = c.fg_slot;
  }
  if (guardOkVisible && targetFgSlot < 0) targetFgSlot = 1; // Default VC
  if (guardOkVisible && attackerFgSlot < 0) {
    const restedFront = atkSide.circles.filter((c) => c.occupied && c.rested && c.fg_slot <= 2);
    if (restedFront.length > 0) {
      restedFront.sort((a, b) => b.power - a.power);
      attackerFgSlot = restedFront[0].fg_slot;
    } else {
      attackerFgSlot = 1;
    }
  }

  // Open <dialog> modals
  const openDialog = Array.from(document.querySelectorAll('dialog[open]')).find(isVisible) || null;
  let dialogOpen = false;
  let dialogTitle = '';
  let dialogMessage = '';
  let dialogKind = '';
  let dialogOptions = [];
  let dialogHasConfirm = false;
  let dialogConfirmEnabled = false;
  let dialogHasDecline = false;
  let dialogHasNone = false;

  if (openDialog) {
    dialogOpen = true;
    dialogTitle = (
      openDialog.querySelector('#battleChoiceTitle, #choiceTitle, h2, h3, .dialog-title')?.textContent || ''
    ).trim();
    dialogMessage = (
      openDialog.querySelector('#choiceHint, #battleChoiceText, #choiceMessage, #choiceSub, p, .dialog-desc')?.textContent || ''
    ).trim();

    const confirmBtn = openDialog.querySelector('#choiceConfirm');
    dialogHasConfirm = isVisible(confirmBtn);
    dialogConfirmEnabled = dialogHasConfirm && !confirmBtn.disabled;

    const declineBtn = openDialog.querySelector('#choiceDecline');
    dialogHasDecline = isVisible(declineBtn) && !declineBtn.disabled;

    const noneBtn = openDialog.querySelector('#choiceNone');
    dialogHasNone = isVisible(noneBtn) && !noneBtn.disabled;

    const battleOpts = Array.from(openDialog.querySelectorAll('#battleChoiceOptions button'));
    const choiceOpts = Array.from(openDialog.querySelectorAll('#choiceOptions button.choice-opt'));
    const genericBtns = (battleOpts.length === 0 && choiceOpts.length === 0)
      ? Array.from(openDialog.querySelectorAll('button')).filter(
          (b) => isVisible(b) && b !== confirmBtn && b !== declineBtn && b !== noneBtn
        )
      : [];

    if (battleOpts.length > 0) {
      const hasEnergy = battleOpts.some((b) => b.getAttribute('value') === 'energy');
      dialogKind = hasEnergy ? 'eb7' : 'boost';
      dialogOptions = battleOpts.filter(isVisible).map((b) => ({
        value: b.getAttribute('value') || '',
        label: (b.textContent || '').trim(),
        fg_id: '',
        is_effect_target: false,
        selected: false,
        disabled: b.disabled,
      }));
    } else if (choiceOpts.length > 0) {
      const hasYes = choiceOpts.some((b) => b.getAttribute('data-choice') === 'yes');
      dialogKind = hasYes ? 'choice_yes_no' : 'choice_pick';
      dialogOptions = choiceOpts.filter(isVisible).map((b) => ({
        value: b.getAttribute('data-choice') || b.getAttribute('value') || '',
        label: (b.getAttribute('aria-label') || b.querySelector('img')?.getAttribute('alt') || b.textContent || '').trim(),
        fg_id: b.getAttribute('data-id') || b.getAttribute('data-detail-card') || b.querySelector('[data-id]')?.getAttribute('data-id') || '',
        is_effect_target: b.classList.contains('effect-target'),
        selected: b.classList.contains('selected') || b.getAttribute('aria-pressed') === 'true',
        disabled: b.disabled,
      }));
    } else if (genericBtns.length > 0) {
      if (/eb7|7 energy/i.test(dialogTitle + ' ' + dialogMessage)) dialogKind = 'eb7';
      else if (/resolve first|auto/i.test(dialogTitle + ' ' + dialogMessage)) dialogKind = 'auto_order';
      else dialogKind = 'other';
      dialogOptions = genericBtns.map((b, i) => ({
        value: b.getAttribute('data-choice') || b.getAttribute('value') || String(i),
        label: (b.textContent || '').trim(),
        fg_id: b.getAttribute('data-id') || b.getAttribute('data-detail-card') || '',
        is_effect_target: b.classList.contains('effect-target'),
        selected: b.classList.contains('selected') || b.getAttribute('aria-pressed') === 'true',
        disabled: b.disabled,
      }));
    }
  }

  // Unit [ACT] Ability Menu (.ability-menu[role="menu"])
  const abilityMenu = document.querySelector('.ability-menu[role="menu"], .ability-menu');
  const abilityMenuOpen = isVisible(abilityMenu);
  const abilityItems = abilityMenuOpen
    ? Array.from(abilityMenu.querySelectorAll('button.ability-item'))
        .filter((b) => isVisible(b) && !b.disabled)
        .map((b) => ({
          id: b.getAttribute('data-unit-ability') || '',
          slot: b.getAttribute('data-unit-slot') || '',
          label: ((b.textContent || '') + ' ' + (b.getAttribute('data-tip') || '')).trim(),
        }))
    : [];

  return {
    in_game: true,
    game_over: gameOver,
    winner_text: winnerText,
    my_seat: mySeat,
    turn_number: turnNumber,
    turn_owner: turnOwner,
    phase_name: phaseName,
    prompt_title: promptTitle,
    prompt_message: promptMessage,
    my_player: myPlayer,
    opp_player: oppPlayer,
    hand,
    mulligan_go_visible: mulliganGoVisible,
    ride_go_visible: rideGoVisible,
    ride_go_enabled: rideGoEnabled,
    hand_order_go_visible: handOrderGoVisible,
    guard_ok_visible: guardOkVisible,
    guard_shield: guardShield,
    guardian_count: guardianCount,
    phase_steps_enabled: phaseStepsEnabled,
    attacker_fg_slot: attackerFgSlot,
    target_fg_slot: targetFgSlot,
    dialog_open: dialogOpen,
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
    prompt_decline_visible: promptDeclineVisible,
  };
}
"""

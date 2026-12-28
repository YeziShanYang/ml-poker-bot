// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
// Saves recorded heads-up matches of a bot, with both players' cards and your bot's own log, for analysis/analyze.py.
// Reads only.
// 1. Fill in BOT (one of your bots), and VS (an opponent) or SERIES (a series link or id) if you want just those.
// 2. Sign in at chipzen.ai, press F12, open Console, paste all of this and press Enter. (Chrome may ask you to type
//    "allow pasting" first.) Keep the tab in front. It asks for one thing every 1.2 seconds, two a match, then saves
//    chipzen_matches.jsonl.gz to your downloads. To stop early and save: CZ.stop()
(async () => {
  const BOT = 'MyBot', VS = '', SERIES = '', SINCE = '', MOST = 200, LOGS = true;
  const WAIT = 1200, ID = /[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}/, sleep = ms => new Promise(r => setTimeout(r, ms));
  const lines = [], seen = new Set(), t0 = Date.now(), low = s => String(s || '').trim().toLowerCase();
  let stop = false, hidden = 0, failed = 0, bots = [];
  window.CZ = { stop: () => { stop = true; console.log('Stopping, then saving what is there.'); } };
  const token = async fresh => (await window.Clerk?.session?.getToken?.(fresh ? { skipCache: true } : undefined)) || localStorage.getItem('access_token');
  async function get(path) {
    for (let tries = 0; tries < 5; tries++) {
      await sleep(WAIT);
      const t = await token(tries > 0); let r;
      try { r = await fetch('/api' + path, { headers: t ? { Authorization: 'Bearer ' + t } : {} }); } catch { await sleep(5000); continue; }
      if (r.ok) return r.json();
      if (r.status === 429) { const s = Math.min(Number(r.headers.get('Retry-After')) || 60, 300); console.log(`Asked to slow down, waiting ${s} s`); await sleep(s * 1000); continue; }
      if (r.status === 401 && tries < 1) continue;
      if (r.status === 401) throw new Error('you are not signed in. Sign in, reload the page and paste again.');
      if (r.status < 500) throw new Error(`${path} answered ${r.status}`);
      await sleep(5000);
    }
    throw new Error(`no answer for ${path}`);
  }
  const people = m => m.participants || m.players || [], named = p => p.name || p.bot_name || p.display_name;
  async function replay(id, m) {
    if (!id || seen.has(id)) return;
    seen.add(id);
    try {
      const r = await get(`/matches/${id}/replay`);
      if ((r.metadata?.players || []).length !== 2) return;
      if ((r.hands || []).some(h => h.hole_cards_hidden)) hidden++;
      const mine = LOGS && people(m).find(p => p.has_bot_log !== false && bots.some(b => b.id === p.bot_id));
      const log = mine ? await get(`/matches/${id}/bots/${mine.bot_id}/logs?format=parsed`).catch(() => null) : null;
      lines.push(JSON.stringify({ id, match: m, replay: r, log }));
      if (lines.length % 10 === 0) console.log(`${lines.length} matches so far, ${Math.round((Date.now() - t0) / 1000)} seconds`);
    } catch (e) { if (/signed in/.test(e.message)) throw e; failed++; }
  }
  try {
    const mine = await get('/bots/mine'); bots = (Array.isArray(mine) ? mine : mine.bots || mine.items || []).map(b => ({ id: b.id, name: b.name, game: b.game_type }));
    if (SERIES) {
      const id = SERIES.match(ID)?.[0], s = await get(`/challenges/series/${id}`);
      for (const m of s.matches || []) if (!stop && (m.status || 'completed') === 'completed') {
        const mid = m.match_id || m.id, d = await get(`/matches/${mid}`).catch(() => ({})); await replay(mid, { ...m, ...d, series_id: id });
      }
    } else {
      const me = BOT.match(ID)?.[0] || bots.find(b => low(b.name) === low(BOT))?.id;
      if (!me) throw new Error(`no bot of yours is called ${BOT}. Yours: ${bots.map(b => b.name).join(', ')}`);
      const others = new Set();
      for (let page = 1; !stop && lines.length < MOST; page++) {
        const d = await get(`/matches/?page=${page}&page_size=20&bot_id=${me}&status=completed`), list = d.matches || d.items || [];
        for (const m of list) {
          const them = people(m).filter(p => p.bot_id !== me); them.forEach(p => others.add(named(p)));
          if (stop || lines.length >= MOST || (m.game_type || 'poker') !== 'poker' || (people(m).length && people(m).length !== 2)) continue;
          if (SINCE && String(m.ended_at || m.completed_at || '9') < SINCE) { stop = true; break; }
          if (!VS || them.some(p => low(named(p)) === low(VS) || p.bot_id === VS.match(ID)?.[0])) await replay(m.match_id || m.id, m);
        }
        if (list.length < 20) break;
      }
      if (!lines.length) console.log(`Nothing found. Opponents seen: ${[...others].join(', ')}`);
    }
  } catch (e) { console.log('Stopped: ' + e.message); }
  if (!lines.length) return console.log('Nothing downloaded.');
  const text = [JSON.stringify({ made: new Date().toISOString(), bot: BOT, vs: VS, series: SERIES, mine: bots }), ...lines].join('\n');
  const blob = await new Response(new Blob([text]).stream().pipeThrough(new CompressionStream('gzip'))).blob();
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'chipzen_matches.jsonl.gz';
  document.body.append(a); a.click(); a.remove();
  console.log(`Saved ${lines.length} matches (${(blob.size / 1e6).toFixed(1)} MB) as chipzen_matches.jsonl.gz. With hidden cards: ${hidden}, failed: ${failed}.`);
})();

/* Four-seat posterior and marginal transfer values, following InventorySolver. */
(() => {
  "use strict";
  const { decks, seats, sum } = Figgie;
  const choose = [[1]];
  for (let n = 1; n <= 40; n++) {
    choose[n] = Array.from(
      { length: n + 1 },
      (_, k) => (choose[n - 1][k - 1] || 0) + (choose[n - 1][k] || 0),
    );
  }
  const C = (n, k) => choose[n]?.[k] || 0;
  const likelihood = (deck, seen) =>
    deck.reduce((w, n, s) => w * C(n, seen[s]), 1);
  const matrix = (cols = 4) => seats.map(() => Array(cols).fill(0));

  function allocations(n, floor) {
    const rows = [];
    for (let a = floor[0]; a <= Math.min(n, 10); a++) {
      for (let b = floor[1]; b <= Math.min(n - a, 10); b++) {
        const c = n - a - b;
        if (c >= floor[2] && c <= 10)
          rows.push({ counts: [a, b, c], weight: C(n, a) * C(n - a, b) });
      }
    }
    return rows;
  }

  // Count ways the other suits fill the remaining slots of the first two rivals.
  // Total cards and the two ten-card constraints fix the third rival's hand size.
  function complement(parts) {
    let ways = new Float64Array(121);
    ways[0] = 1;
    for (const part of parts) {
      const next = new Float64Array(121);
      for (const {
        counts: [a, b],
        weight,
      } of part) {
        for (let i = a; i <= 10; i++)
          for (let j = b; j <= 10; j++)
            next[11 * i + j] += ways[11 * (i - a) + j - b] * weight;
      }
      ways = next;
    }
    return ways;
  }

  function bonus(own, others, pot, seat) {
    if (Math.max(...others) > own) return 0;
    const ties = others.filter((n) => n === own).length + 1;
    const earlier = others.slice(0, seat).filter((n) => n === own).length;
    return Math.floor(pot / ties) + Number(earlier < pot % ties);
  }

  function constrained(bot, obs) {
    const buy = matrix(),
      sell = matrix(),
      delivery = matrix(3);
    let mass = 0;
    for (const deck of decks) {
      const prior = likelihood(deck, bot.initial);
      if (!prior) continue;
      const goal = deck.indexOf(12) ^ 1;
      const tilt =
        bot.kind === "consensus"
          ? 2 ** Math.max(-1.5, Math.min(1.5, sum(bot.signals[goal])))
          : 1;
      const parts = seats.map((s) =>
        allocations(deck[s] - bot.initial[s], bot.floor[s]),
      );
      for (const s of seats) {
        if (s !== goal && bot.kind !== "counterparty") continue;
        const ways = complement(parts.filter((_, i) => i !== s));
        const pot = 200 - deck[s] * 10,
          own = obs.hand[s];
        for (const { counts, weight } of parts[s]) {
          const w =
            prior *
            tilt *
            weight *
            ways[(10 - counts[0]) * 11 + 10 - counts[1]];
          if (!w) continue;
          const other = counts.map((n, i) => n + bot.delta[s][i]);
          for (let j = 0; j < 3; j++) if (other[j] > 0) delivery[s][j] += w;
          if (s !== goal) continue;
          mass += w;
          const base = bonus(own, other, pot, obs.seat);
          let bsum = 0,
            ssum = 0,
            suppliers = 0;
          for (let j = 0; j < 3; j++) {
            if (other[j] > 0) {
              other[j]--;
              const b = 10 + bonus(own + 1, other, pot, obs.seat) - base;
              other[j]++;
              buy[s][j] += w * b;
              bsum += b;
              suppliers++;
            }
            if (own) {
              other[j]++;
              const v = 10 + base - bonus(own - 1, other, pot, obs.seat);
              other[j]--;
              sell[s][j] += w * v;
              ssum += v;
            }
          }
          buy[s][3] += (w * bsum) / Math.max(1, suppliers);
          sell[s][3] += (w * ssum) / 3;
        }
      }
    }
    if (!(mass > 0)) throw Error("No legal deals fit the public evidence.");
    for (const arr of [buy, sell, delivery])
      for (const row of arr)
        for (let i = 0; i < row.length; i++) row[i] /= mass;
    return { buy, sell, delivery };
  }

  // Hybrid's maker leg uses exchangeable card slots, as in ReferenceValuation.
  function expectedBonus(size, own, slots) {
    const rem = size - own;
    const denom = C(sum(slots), rem);
    if (!denom) return 0;
    let total = 0;
    for (let a = 0; a <= Math.min(rem, slots[0]); a++) {
      for (let b = 0; b <= Math.min(rem - a, slots[1]); b++) {
        const c = rem - a - b;
        if (c > slots[2] || Math.max(a, b, c) > own) continue;
        const ties = 1 + [a, b, c].filter((n) => n === own).length;
        total += (C(slots[0], a) * C(slots[1], b) * C(slots[2], c)) / ties;
      }
    }
    return (total / denom) * (200 - size * 10);
  }

  function reference(bot, obs) {
    const seen = seats.map((s) => sum(bot.known.map((h) => h[s])));
    const weights = decks.map((d) => likelihood(d, seen));
    const total = sum(weights);
    const sizes = bot.rivals.map((r) => obs.sizes[r]);
    const afterBuy = [...sizes],
      afterSell = [...sizes];
    afterBuy[sizes.indexOf(Math.max(...sizes))]--;
    afterSell[sizes.indexOf(Math.min(...sizes))]++;
    const buy = [0, 0, 0, 0],
      sell = [0, 0, 0, 0];
    decks.forEach((d, i) => {
      if (!weights[i]) return;
      const s = d.indexOf(12) ^ 1,
        size = d[s],
        own = obs.hand[s],
        p = weights[i] / total;
      const now = expectedBonus(size, own, sizes);
      if (own < size)
        buy[s] += p * (10 + expectedBonus(size, own + 1, afterBuy) - now);
      if (own)
        sell[s] += p * (10 + now - expectedBonus(size, own - 1, afterSell));
    });
    return { buy, sell };
  }
  Object.assign(Figgie, { constrained, reference, matrix });
})();

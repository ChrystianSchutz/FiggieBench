/* Browser policies use only a seat observation and the stream of public events. */
(() => {
  "use strict";
  const { seats, sum, constrained, reference, matrix } = Figgie;
  const supply = [1, 2, 4, 7, 12],
    demand = [2, 5, 8, 12, 18];
  const makerAsks = [2, 5, 9, 16, 28];
  function remember(history, item) {
    history.push(item);
    if (history.length > 24) history.shift();
  }
  function roundEven(x) {
    return x % 1 === 0.5 ? 2 * Math.round(x / 2) : Math.round(x);
  }
  class Bot {
    constructor(kind, obs) {
      this.kind = kind;
      this.seat = obs.seat;
      this.rivals = seats.filter((i) => i !== obs.seat);
      this.initial = [...obs.hand];
      this.delta = matrix(3);
      this.floor = matrix(3);
      this.signals = matrix(3);
      this.known = matrix();
      this.known[this.seat] = [...obs.hand];
      this.tape = [5, 5, 5, 5];
      this.fills = seats.map(() => ({ bid: [], ask: [] }));
      this.live = new Map();
      this.quality = { bid: [], ask: [] };
      this.takes = [];
    }

    signal(actor, s, side, price, weight) {
      const col = this.rivals.indexOf(actor);
      if (col < 0) return;
      const factor = (price - 5) / (price + 5);
      this.signals[s][col] =
        weight * (side === "bid" ? Math.max(0, factor) : Math.min(0, factor));
    }

    expire(key) {
      const order = this.live.get(key);
      if (order) {
        remember(this.quality[order.side], 0);
        this.live.delete(key);
      }
    }

    observe(e) {
      const { actor, suit: s, side, price } = e;
      if (e.type === "clear") {
        for (const key of this.live.keys()) this.expire(key);
        return;
      }
      const key = s + side;
      if (e.type === "cancel") {
        if (actor === this.seat) this.expire(key);
        return;
      }
      const seller =
        e.type === "trade" ? e.seller : side === "ask" ? actor : -1;
      const col = this.rivals.indexOf(seller);
      if (col >= 0)
        this.floor[s][col] = Math.max(
          this.floor[s][col],
          1 - this.delta[s][col],
        );
      if (e.type === "quote") {
        this.signal(actor, s, side, price, 0.5);
        this.expire(key);
        if (this.kind === "hybrid" && actor === this.seat && this.marks)
          this.live.set(key, {
            side,
            values: (side === "bid" ? this.marks.buy : this.marks.sell)[s],
          });
        return;
      }
      const buyerCol = this.rivals.indexOf(e.buyer);
      if (buyerCol >= 0) this.delta[s][buyerCol]++;
      if (col >= 0) this.delta[s][col]--;
      this.known[e.buyer][s]++;
      this.known[e.seller][s] = Math.max(0, this.known[e.seller][s] - 1);
      if (e.buyer !== this.seat && e.seller !== this.seat)
        this.tape[s] = 0.65 * this.tape[s] + 0.35 * Math.min(25, price);
      this.signal(e.buyer, s, "bid", price, e.buyer === actor ? 1 : 0.75);
      this.signal(e.seller, s, "ask", price, e.seller === actor ? 1 : 0.75);
      const passive = side === "bid" ? "ask" : "bid";
      if (actor !== this.seat) {
        const j = this.rivals.indexOf(actor);
        remember(this.fills[s][passive], [price, j]);
        if (
          this.live.has(s + passive) &&
          [e.buyer, e.seller].includes(this.seat)
        ) {
          const mark = this.live.get(s + passive).values[j];
          const edge = passive === "bid" ? mark - price : price - mark;
          remember(this.quality[passive], Math.min(1, Math.max(0, edge / 2.5)));
          this.live.delete(s + passive);
        }
      }
    }

    act(obs, inspectCandidate) {
      const v = constrained(this, obs);
      let action = { kind: "noop" },
        best = 0;
      function consider(score, kind, suit, price) {
        inspectCandidate?.(score, kind, suit, price);
        if (score <= best) return;
        best = score;
        action = price === undefined ? { kind, suit } : { kind, suit, price };
      }
      for (const s of seats) {
        const { bid, ask } = obs.book[s];
        if (ask && ask.owner !== this.seat && ask.price <= obs.cash)
          consider(
            v.buy[s][this.rivals.indexOf(ask.owner)] - ask.price,
            "buy",
            s,
          );
        if (bid && bid.owner !== this.seat && obs.hand[s])
          consider(
            bid.price - v.sell[s][this.rivals.indexOf(bid.owner)],
            "sell",
            s,
          );
        if (this.kind === "consensus")
          this.inventoryQuotes(s, obs, v, consider);
        if (this.kind === "counterparty")
          this.counterpartyQuotes(s, obs, v, consider);
      }
      if (this.kind === "hybrid") {
        this.marks = v;
        const takeEdge = best;
        const fundamentals = reference(this, obs);
        for (const s of seats)
          this.hybridQuotes(s, obs, fundamentals, consider);
        remember(this.takes, Number(takeEdge >= 2.5));
      }
      return action;
    }

    inventoryQuotes(s, obs, v, consider) {
      const { bid, ask } = obs.book[s],
        anchor = this.tape[s];
      const low = (bid?.price || 0) + 1,
        high = (ask?.price || 1001) - 1;
      const cap = Math.min(high, obs.cash),
        buy = v.buy[s][3],
        sell = v.sell[s][3];
      if (bid?.owner !== this.seat && low <= cap) {
        for (const target of [
          low,
          roundEven(anchor * 0.6),
          roundEven(anchor),
          roundEven(anchor + 2),
        ]) {
          const p = Math.max(low, Math.min(cap, target));
          consider(
            0.35 * Math.min(1, (p / anchor) ** 1.5) * (buy - p),
            "bid",
            s,
            p,
          );
        }
      }
      if (obs.hand[s] && ask?.owner !== this.seat && low <= high) {
        for (const target of [
          roundEven(anchor),
          roundEven(anchor + 2),
          roundEven(1.8 * anchor),
          roundEven(sell + 3),
        ]) {
          const p = Math.max(low, Math.min(high, target));
          consider(
            0.35 * Math.min(1, (anchor / p) ** 2) * (p - sell),
            "offer",
            s,
            p,
          );
        }
      }
    }

    counterpartyQuotes(s, obs, v, consider) {
      const { bid, ask } = obs.book[s];
      const low = (bid?.price || 0) + 1,
        high = (ask?.price || 1001) - 1;
      for (const side of ["bid", "ask"]) {
        const buying = side === "bid";
        if (obs.book[s][side]?.owner === this.seat || (!buying && !obs.hand[s]))
          continue;
        const upper = buying ? Math.min(high, obs.cash) : high;
        if (low > upper) continue;
        const ladder = buying ? supply : makerAsks;
        const samples = ladder
          .flatMap((p) => this.rivals.map((_, j) => [p, j]))
          .concat(this.fills[s][side]);
        const bins = new Map();
        for (const [t, j] of samples) {
          if (buying ? t > upper : t < low) continue;
          const p = Math.min(upper, Math.max(low, t));
          const chance = buying ? v.delivery[s][j] : 1;
          if (!chance) continue;
          const bin = bins.get(p) || { chance: 0, value: 0 };
          bin.chance += chance;
          bin.value += (buying ? v.buy : v.sell)[s][j];
          bins.set(p, bin);
        }
        let chance = 0,
          value = 0;
        for (const p of [...bins.keys()].sort((a, b) =>
          buying ? a - b : b - a,
        )) {
          chance += bins.get(p).chance;
          value += bins.get(p).value;
          const surplus = buying ? value - p * chance : p * chance - value;
          consider(
            (0.55 * surplus) / samples.length,
            buying ? "bid" : "offer",
            s,
            p,
          );
        }
      }
    }

    hybridQuotes(s, obs, values, consider) {
      const { bid, ask } = obs.book[s];
      const low = (bid?.price || 0) + 1,
        high = (ask?.price || 1001) - 1;
      const continuation = 0.65 * Math.min(1, Math.max(0, 95 - obs.turn) / 32);
      for (const side of ["bid", "ask"]) {
        const buying = side === "bid";
        if (obs.book[s][side]?.owner === this.seat || (!buying && !obs.hand[s]))
          continue;
        const value = buying ? values.buy[s] : values.sell[s];
        const extra = (buying ? demand : supply).map((p) =>
          Math.max(0, buying ? p - value : value - p),
        );
        const fair =
          value +
          ((buying ? 1 : -1) * continuation * sum(extra)) / extra.length;
        const min = buying ? low : Math.max(low, Math.ceil(fair));
        const max = buying ? Math.min(high, obs.cash, Math.floor(fair)) : high;
        if (min > max) continue;
        const fills = this.quality[side];
        const quality = (2 + sum(fills)) / (8 + fills.length);
        const takeRate = (2 + sum(this.takes)) / (8 + this.takes.length);
        const weight = Math.min(
          1,
          (0.55 * Math.sqrt(quality / 0.25) * (1 - 0.5 * takeRate)) / 0.875,
        );
        const ladder = buying ? supply : [...demand].reverse();
        for (const [i, t] of ladder.entries()) {
          if (buying ? t > max : t < min) break;
          const p = Math.min(max, Math.max(min, t));
          const edge =
            (buying ? fair - p : p - fair) - 0.5 - 0.12 * Math.abs(fair);
          consider(
            (weight * edge * (i + 1)) / ladder.length,
            buying ? "bid" : "offer",
            s,
            p,
          );
        }
      }
    }
  }
  Figgie.Bot = Bot;
})();

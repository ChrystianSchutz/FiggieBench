/* Standard four-seat Figgie rules. Suits follow the benchmark's canonical order. */
(() => {
  "use strict";
  const suits = ["Spades", "Clubs", "Hearts", "Diamonds"];
  const seats = [0, 1, 2, 3];
  const sum = (values) => values.reduce((a, b) => a + b, 0);
  const emptyBook = () => suits.map(() => ({ bid: null, ask: null }));
  const decks = [];
  for (const common of seats) {
    for (const small of seats) {
      if (small !== common)
        decks.push(
          seats.map((i) => (i === common ? 12 : i === small ? 8 : 10)),
        );
    }
  }

  function deal(random = Math.random) {
    const counts = decks[Math.floor(random() * decks.length)];
    const cards = seats.flatMap((i) => Array(counts[i]).fill(i));
    for (let i = cards.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [cards[i], cards[j]] = [cards[j], cards[i]];
    }
    const hands = seats.map(() => [0, 0, 0, 0]);
    cards.forEach((s, i) => hands[Math.floor(i / 10)][s]++);
    return hands;
  }

  class Market {
    constructor(hands = deal()) {
      if (
        !Array.isArray(hands) ||
        hands.length !== 4 ||
        hands.some(
          (h) =>
            !Array.isArray(h) ||
            h.length !== 4 ||
            h.some((n) => !Number.isInteger(n) || n < 0) ||
            sum(h) !== 10,
        )
      )
        throw Error("Invalid four-seat deal.");
      const totals = seats
        .map((s) => sum(hands.map((h) => h[s])))
        .sort((a, b) => a - b);
      if (totals.join() !== "8,10,10,12")
        throw Error("Invalid deck composition.");
      this.hands = hands.map((h) => [...h]);
      this.cash = [300, 300, 300, 300];
      this.book = emptyBook();
      this.events = [];
      this.turn = 0;
    }

    view(seat) {
      return {
        seat,
        hand: [...this.hands[seat]],
        cash: this.cash[seat],
        sizes: this.hands.map(sum),
        book: this.book.map((q) => ({
          bid: q.bid && { ...q.bid },
          ask: q.ask && { ...q.ask },
        })),
        turn: this.turn,
      };
    }

    apply(actor, action) {
      const { kind, suit, price } = action;
      const q = this.book[suit];
      if (kind === "noop") return [];
      if (kind === "cancel") {
        const removed = [];
        for (const s of seats)
          for (const side of ["bid", "ask"]) {
            const order = this.book[s][side];
            if (
              order?.owner !== actor ||
              (suit != null && s !== suit) ||
              (action.side != null && side !== action.side)
            )
              continue;
            removed.push({
              type: "cancel",
              actor,
              suit: s,
              side,
              price: order.price,
            });
            this.book[s][side] = null;
          }
        if (!removed.length) throw Error("You have no matching open orders.");
        this.events.push(...removed);
        return removed;
      }
      if (!q || !["bid", "offer", "buy", "sell"].includes(kind))
        throw Error("Unknown order.");
      const buying = kind === "buy" || kind === "bid";
      const side = buying ? "bid" : "ask";
      const other = buying ? q.ask : q.bid;
      const posting = kind === "bid" || kind === "offer";
      if (posting && (!Number.isInteger(price) || price < 1 || price > 1000))
        throw Error("Enter a whole price between 1 and 1,000.");
      if (kind === "bid" && price > this.cash[actor])
        throw Error("Your bid exceeds your cash.");
      if (!buying && !this.hands[actor][suit])
        throw Error("You hold no cards of this suit.");
      if (
        !posting ||
        (other && (buying ? price >= other.price : price <= other.price))
      ) {
        if (!other) throw Error("There is no matching order.");
        if (other.owner === actor)
          throw Error("You cannot trade with yourself.");
        const buyer = buying ? actor : other.owner;
        const seller = buying ? other.owner : actor;
        if (this.cash[buyer] < other.price)
          throw Error("The buyer has insufficient cash.");
        if (!this.hands[seller][suit])
          throw Error("The seller has no card to deliver.");
        this.cash[buyer] -= other.price;
        this.cash[seller] += other.price;
        this.hands[buyer][suit]++;
        this.hands[seller][suit]--;
        this.book = emptyBook();
        const events = [
          {
            type: "trade",
            actor,
            buyer,
            seller,
            side,
            suit,
            price: other.price,
          },
          { type: "clear" },
        ];
        this.events.push(...events);
        return events;
      }
      if (q[side] && (buying ? price <= q.bid.price : price >= q.ask.price))
        throw Error(
          buying
            ? "Bid above the current bid."
            : "Offer below the current ask.",
        );
      q[side] = { owner: actor, price };
      const event = { type: "quote", actor, side, suit, price };
      this.events.push(event);
      return [event];
    }

    settle() {
      const counts = seats.map((s) => sum(this.hands.map((h) => h[s])));
      const common = counts.indexOf(12);
      const goal = common ^ 1;
      const holdings = this.hands.map((h) => h[goal]);
      const winners = seats.filter(
        (p) => holdings[p] === Math.max(...holdings),
      );
      const bonus = 200 - 10 * counts[goal];
      const rows = seats.map((seat) => {
        const rank = winners.indexOf(seat);
        const share =
          rank < 0
            ? 0
            : Math.floor(bonus / winners.length) +
              Number(rank < bonus % winners.length);
        const payout = holdings[seat] * 10;
        return {
          seat,
          cards: holdings[seat],
          payout,
          share,
          cash: this.cash[seat],
          profit: this.cash[seat] + payout + share - 350,
        };
      });
      return { counts, common, goal, rows };
    }
  }
  globalThis.Figgie = { Market, seats, suits, decks, sum };
})();

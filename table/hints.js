/* Pure ticket and market-feedback rules, kept apart from the DOM so Node can test them. */
(() => {
  "use strict";
  const { seats } = Figgie;

  // A locked market has no price that posts as a new Bid and as a new Offer.
  function lockedSpread(quote) {
    return Boolean(quote.bid && quote.ask && quote.ask.price - quote.bid.price <= 1);
  }

  // Suggest the lowest price strictly inside the spread, so that the same value
  // posts as a new Bid and as a new Offer. Return null when no such price exists.
  function priceHint(quote, cash) {
    const low = (quote.bid?.price ?? 0) + 1;
    const high = Math.min(quote.ask ? quote.ask.price - 1 : 1000, cash);
    return low <= high ? low : null;
  }

  // Replay the events since the previous render. Return the quote cells that lost
  // their order (cancelled or cleared by a trade and not quoted again) and the
  // trades in the order they happened.
  function bookChanges(previousBook, events) {
    const id = (suit, side) => suit + ":" + side;
    const open = new Set();
    const removed = new Set();
    for (const suit of seats)
      for (const side of ["bid", "ask"])
        if (previousBook[suit][side]) open.add(id(suit, side));
    const trades = [];
    for (const e of events) {
      if (e.type === "quote") {
        removed.delete(id(e.suit, e.side));
        open.add(id(e.suit, e.side));
      }
      if (e.type === "cancel") {
        open.delete(id(e.suit, e.side));
        removed.add(id(e.suit, e.side));
      }
      if (e.type === "trade") trades.push(e);
      if (e.type === "clear") {
        for (const cell of open) removed.add(cell);
        open.clear();
      }
    }
    const cells = [...removed].map((cell) => {
      const [suit, side] = cell.split(":");
      return { suit: Number(suit), side };
    });
    return { removed: cells, trades };
  }

  // The banner names the player's own latest trade when there is one, otherwise
  // the latest trade, and counts the rest so it never hides trades on the tape.
  function featuredTrade(trades, human) {
    if (!trades.length) return null;
    const trade =
      trades.findLast((e) => e.buyer === human || e.seller === human) ?? trades.at(-1);
    return { trade, others: trades.length - 1 };
  }

  Object.assign(Figgie, { lockedSpread, priceHint, bookChanges, featuredTrade });
})();

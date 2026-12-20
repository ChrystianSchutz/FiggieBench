/* Keep suit names readable in prose, quiz choices and market labels alike. */
(() => {
  const match = /\b(?:spades?|clubs?|hearts?|diamonds?)\b|[♠♣♥♦]/gi;
  Figgie.colorSuits = function colorSuits(root) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (
        !node.parentElement.closest(".suit-token, script, style") &&
        node.nodeValue.search(match) >= 0
      )
        nodes.push(node);
    }
    for (const node of nodes) {
      const fragment = document.createDocumentFragment();
      const text = node.nodeValue;
      let index = 0;
      for (const token of text.matchAll(match)) {
        fragment.append(text.slice(index, token.index));
        const span = document.createElement("span");
        span.className =
          "suit-token " +
          (/^(?:heart|diamond|♥|♦)/i.test(token[0])
            ? "suit-red"
            : "suit-black");
        span.textContent = token[0];
        fragment.append(span);
        index = token.index + token[0].length;
      }
      fragment.append(text.slice(index));
      node.replaceWith(fragment);
    }
  };
})();

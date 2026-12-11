/* Small, text-only answer formatter. Model HTML is never interpreted. */
(() => {
  function inline(target, value) {
    const pattern = /\*\*([^*\n]+)\*\*|`([^`\n]+)`/g;
    let offset = 0;
    for (const match of value.matchAll(pattern)) {
      target.appendChild(document.createTextNode(value.slice(offset, match.index)));
      const emphasis = document.createElement(match[1] ? 'strong' : 'code');
      emphasis.textContent = match[1] || match[2];
      target.appendChild(emphasis);
      offset = match.index + match[0].length;
    }
    target.appendChild(document.createTextNode(value.slice(offset)));
  }

  function render(target, value) {
    target.replaceChildren();
    let paragraph = null, list = null, listKind = null;
    const lines = String(value || '').replace(/\r\n?/g, '\n').split('\n');
    for (const line of lines) {
      if (!line.trim()) { paragraph = list = listKind = null; continue; }
      const bullet = line.match(/^\s*(?:[-*•]\s+|\d+[.)、]\s+)(.+)$/);
      if (bullet) {
        const kind = /^\s*\d/.test(line) ? 'ol' : 'ul';
        if (!list || listKind !== kind) {
          list = document.createElement(kind); target.appendChild(list); listKind = kind;
        }
        const item = document.createElement('li'); inline(item, bullet[1]); list.appendChild(item);
        paragraph = null;
      } else {
        list = listKind = null;
        const heading = line.match(/^#{1,6}\s+(.+)$/);
        if (!paragraph || heading) {
          paragraph = document.createElement('p'); target.appendChild(paragraph);
        } else { paragraph.appendChild(document.createElement('br')); }
        if (heading) {
          const label = document.createElement('strong'); inline(label, heading[1]); paragraph.appendChild(label); paragraph = null;
        } else { inline(paragraph, line); }
      }
    }
  }
  window.ChatFormatting = Object.freeze({render});
})();

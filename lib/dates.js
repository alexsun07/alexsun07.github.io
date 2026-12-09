// Date helpers. All display times are UTC+8, independent of the build machine.

const DAY = 86400000;
const TZ_OFFSET = 8 * 3600000;
const WEEKDAYS = ["周日", "周一", "周二", "周三", "周四", "周五", "周六"];

const pad = (n) => String(n).padStart(2, "0");

/** Parse `YYYY-MM-DD` (string or Date) into `{y, m, d}`. */
export function parseDay(value) {
  if (value instanceof Date && !Number.isNaN(value.getTime())) {
    return { y: value.getUTCFullYear(), m: value.getUTCMonth() + 1, d: value.getUTCDate() };
  }
  const m = /^(\d{4})-(\d{1,2})-(\d{1,2})/.exec(String(value ?? ""));
  return m ? { y: Number(m[1]), m: Number(m[2]), d: Number(m[3]) } : null;
}

export const dayString = ({ y, m, d }) => `${y}-${pad(m)}-${pad(d)}`;
export const weekday = ({ y, m, d }) => WEEKDAYS[new Date(Date.UTC(y, m - 1, d)).getUTCDay()];
export const dayLabel = (day, withYear = true) => `${withYear ? `${day.y}年` : ""}${day.m}月${day.d}日`;

const fromUtc = (ms) => {
  const t = new Date(ms);
  return { y: t.getUTCFullYear(), m: t.getUTCMonth() + 1, d: t.getUTCDate() };
};

/** Monday of an ISO week. */
export function isoWeekStart(year, week) {
  const jan4 = Date.UTC(year, 0, 4);
  const offset = (new Date(jan4).getUTCDay() + 6) % 7;
  return fromUtc(jan4 - offset * DAY + (week - 1) * 7 * DAY);
}

export const addDays = ({ y, m, d }, n) => fromUtc(Date.UTC(y, m - 1, d) + n * DAY);

/** Parse a timestamp; values without an offset are taken as UTC+8. */
export function parseInstant(value) {
  if (value instanceof Date) return Number.isNaN(value.getTime()) ? null : value;
  if (value == null || value === "") return null;
  let s = String(value).trim().replace(" ", "T");
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) s += "T00:00:00";
  if (!/(?:Z|[+-]\d{2}:?\d{2})$/i.test(s)) s += "+08:00";
  const t = new Date(s);
  return Number.isNaN(t.getTime()) ? null : t;
}

/** Wall-clock fields of an instant in UTC+8. */
export function local(instant) {
  const t = new Date(instant.getTime() + TZ_OFFSET);
  return {
    y: t.getUTCFullYear(),
    m: t.getUTCMonth() + 1,
    d: t.getUTCDate(),
    hh: pad(t.getUTCHours()),
    mm: pad(t.getUTCMinutes()),
  };
}

export const isoLocal = (instant) => {
  const l = local(instant);
  return `${l.y}-${pad(l.m)}-${pad(l.d)}T${l.hh}:${l.mm}:00+08:00`;
};

/** "12月9日 06:00 – 12月10日 06:00" */
export function windowLabel(start, end) {
  if (!start || !end) return "";
  const a = local(start);
  const b = local(end);
  const withYear = a.y !== b.y;
  const fmt = (l) => `${dayLabel(l, withYear)} ${l.hh}:${l.mm}`;
  return `${fmt(a)} – ${fmt(b)}`;
}

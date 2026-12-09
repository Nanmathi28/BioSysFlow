import { parsePhoneNumberFromString } from 'libphonenumber-js';

// Category-wise colours for "Potential Loss by Category" charts.
// Keyed by category name so each category keeps its colour regardless of bar order.
export const LOSS_CATEGORY_COLORS = {
  Fever: '#3B82F6',
  Hydration: '#10B981',
  Digestive: '#F59E0B',
  Antibiotic: '#8B5CF6',
  Antibiotics: '#8B5CF6',
  Diabetes: '#EF4444',
  'Pain Relief': '#06B6D4',
  Analgesics: '#06B6D4',
  Vitamin: '#84CC16',
  Vitamins: '#84CC16',
  Cardiac: '#EC4899',
  Cardiovascular: '#EC4899',
};

// Fallback palette for categories not in the map above.
const LOSS_FALLBACK_COLORS = [
  '#3b82f6', '#10b981', '#f59e0b', '#8b5cf6',
  '#ef4444', '#06b6d4', '#84cc16', '#ec4899',
];

export function lossCategoryColor(category, index = 0) {
  return LOSS_CATEGORY_COLORS[category] || LOSS_FALLBACK_COLORS[index % LOSS_FALLBACK_COLORS.length];
}

// Royal blue used for all supplier-related charts and progress bars (matches theme primary).
export const SUPPLIER_COLOR = '#3B6FEA';
export const SUPPLIER_BAR_CLASS = 'from-[#4A7DF5] to-[#2C55C9]';
export const SUPPLIER_TRACK_CLASS = 'bg-[#E8EDF7] dark:bg-gray-700';

// Mask a phone number for display, e.g. +91 98765XXXXX. Keeps country code when parseable.
export function maskPhoneNumber(phone) {
  if (!phone) return '';
  const parsed = parsePhoneNumberFromString(phone);
  const national = parsed?.nationalNumber || String(phone).replace(/\D/g, '');
  if (!national) return '';
  const cc = parsed?.countryCallingCode ? `+${parsed.countryCallingCode} ` : '';
  if (national.length <= 5) {
    return cc + national.slice(0, 2) + 'X'.repeat(Math.max(national.length - 2, 0) || 3);
  }
  return cc + national.slice(0, 5) + 'X'.repeat(national.length - 5);
}

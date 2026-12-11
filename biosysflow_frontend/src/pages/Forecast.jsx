import { useState, useEffect, useCallback, useMemo } from 'react';
import {
  ComposedChart, Line, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend
} from 'recharts';
import {
  Activity, AlertCircle, Brain, Calendar, CheckCircle2,
  ClipboardList, Play, PlusCircle, RefreshCw, Search, ShieldAlert
} from 'lucide-react';
import { SectionCard, KPICard, Badge } from '../components/ui';
import { useAuth } from '../context/AuthContext';
import {
  api,
  evaluateForecasts,
  generateForecasts,
  getForecastSummary,
  getMedicineForecast,
  getRecentSales,
  recordCounterSale,
} from '../services/api';

const TIER_META = {
  tier_0_primary_tsb: { label: 'Primary TSB (≥8w)', variant: 'green' },
  tier_1_ma4_short_history: { label: 'MA4 Fallback (4–7w)', variant: 'blue' },
  tier_1_ma4_safety_fallback: { label: 'MA4 Safety Guard', variant: 'low' },
  tier_2_short_history_mean: { label: 'Short Mean (1–3w)', variant: 'high' },
  tier_3_null_insufficient: { label: 'Insufficient History (N/A)', variant: 'gray' },
};

const CHANNEL_BADGE = {
  pos_counter: { label: 'POS Counter', variant: 'blue' },
  pos_import: { label: 'POS Import', variant: 'medium' },
  online_order: { label: 'Online Order', variant: 'green' },
};

function formatUnits(val, digits = 2) {
  if (val === null || val === undefined) return 'Insufficient History (N/A)';
  return `${Number(val).toFixed(digits)} units`;
}

function formatInr(val) {
  if (val === null || val === undefined) return '—';
  return `₹${Number(val).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export default function Forecast() {
  const { user } = useAuth();
  const isAdmin = user?.role === 'admin';
  const canRecordSales = user?.role === 'admin' || user?.role === 'pharmacist';

  const [summary, setSummary] = useState(null);
  const [medicines, setMedicines] = useState([]);
  const [recentSales, setRecentSales] = useState([]);
  const [selectedMedicineId, setSelectedMedicineId] = useState(null);
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [feedback, setFeedback] = useState(null);

  const [generating, setGenerating] = useState(false);
  const [evaluating, setEvaluating] = useState(false);
  const [submittingSale, setSubmittingSale] = useState(false);

  const [searchQuery, setSearchQuery] = useState('');
  const [tierFilter, setTierFilter] = useState('all');

  const todayIso = new Date().toISOString().slice(0, 10);
  const [saleForm, setSaleForm] = useState({
    medicine_id: '',
    sale_date: todayIso,
    quantity_sold: '',
    unit_price: '',
    source_channel: 'pos_counter',
    external_tx_ref: '',
  });

  const loadCoreData = useCallback(async (preserveSelection = true) => {
    try {
      const [summaryRes, salesRes, medRes] = await Promise.all([
        getForecastSummary(),
        getRecentSales(25),
        api.get('/medicines'),
      ]);
      setSummary(summaryRes);
      setRecentSales(salesRes?.items || []);
      const medList = Array.isArray(medRes) ? medRes : [];
      setMedicines(medList);

      setSelectedMedicineId(prev => {
        if (preserveSelection && prev) return prev;
        const items = summaryRes?.items || [];
        const firstActive = items.find(i => i.predicted_qty !== null) || items[0];
        if (firstActive) return firstActive.medicine_id;
        return medList.length > 0 ? medList[0].id : null;
      });

      setSaleForm(prev => {
        if (prev.medicine_id || medList.length === 0) return prev;
        const first = medList[0];
        return {
          ...prev,
          medicine_id: String(first.id),
          unit_price: first.price !== null && first.price !== undefined ? String(first.price) : '',
        };
      });
      setError(null);
    } catch (err) {
      setError(err.message || 'Could not load forecasting data.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadCoreData(false);
  }, [loadCoreData]);

  const loadMedicineDetail = useCallback(async (medId) => {
    if (!medId) {
      setDetail(null);
      return;
    }
    setDetailLoading(true);
    try {
      const res = await getMedicineForecast(medId);
      setDetail(res);
    } catch (err) {
      setFeedback({ type: 'error', text: err.message || 'Could not load medicine forecast details.' });
    } finally {
      setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    loadMedicineDetail(selectedMedicineId);
  }, [selectedMedicineId, loadMedicineDetail]);

  const handleGenerate = async () => {
    setGenerating(true);
    setFeedback(null);
    try {
      const res = await generateForecasts({ max_horizon_weeks: 8 });
      const r = res?.run;
      setFeedback({
        type: 'success',
        text: `Generated ${res?.forecasts_upserted ?? 0} forecast rows for origin week ${r?.forecast_origin_week_start} (${r?.tsb_primary_count ?? 0} Primary TSB, ${r?.fallback_count ?? 0} Fallback, ${r?.insufficient_history_count ?? 0} Insufficient History).`,
      });
      await loadCoreData(true);
      if (selectedMedicineId) await loadMedicineDetail(selectedMedicineId);
    } catch (err) {
      setFeedback({ type: 'error', text: err.message || 'Failed to generate weekly forecasts.' });
    } finally {
      setGenerating(false);
    }
  };

  const handleEvaluate = async () => {
    setEvaluating(true);
    setFeedback(null);
    try {
      const res = await evaluateForecasts({});
      const h1Text = res?.h1_wape_pct !== null && res?.h1_wape_pct !== undefined
        ? ` · Closed h=1 WAPE: ${Number(res.h1_wape_pct).toFixed(2)}%`
        : '';
      setFeedback({
        type: 'success',
        text: `Evaluated ${res?.newly_evaluated ?? 0} newly closed forecast(s) (${res?.total_evaluations ?? 0} total evaluations)${h1Text}.`,
      });
      if (selectedMedicineId) await loadMedicineDetail(selectedMedicineId);
    } catch (err) {
      setFeedback({ type: 'error', text: err.message || 'Failed to evaluate closed weeks.' });
    } finally {
      setEvaluating(false);
    }
  };

  const handleSaleMedicineChange = (medIdStr) => {
    const matched = medicines.find(m => String(m.id) === medIdStr);
    setSaleForm(prev => ({
      ...prev,
      medicine_id: medIdStr,
      unit_price: matched && matched.price !== null && matched.price !== undefined
        ? String(matched.price)
        : prev.unit_price,
    }));
  };

  const handleRecordSale = async (e) => {
    e.preventDefault();
    if (!saleForm.medicine_id || !saleForm.quantity_sold || Number(saleForm.quantity_sold) <= 0) {
      setFeedback({ type: 'error', text: 'Select a medicine and enter a positive quantity sold.' });
      return;
    }
    setSubmittingSale(true);
    setFeedback(null);
    try {
      const payload = {
        items: [
          {
            medicine_id: Number(saleForm.medicine_id),
            sale_date: saleForm.sale_date,
            quantity_sold: Number(saleForm.quantity_sold),
            unit_price: saleForm.unit_price !== '' ? Number(saleForm.unit_price) : null,
            transaction_type: 'sale_standard',
            source_channel: saleForm.source_channel,
            external_tx_ref: saleForm.external_tx_ref.trim() || null,
          },
        ],
      };
      const res = await recordCounterSale(payload);
      setFeedback({
        type: 'success',
        text: res.skipped_duplicates > 0
          ? `Skipped duplicate transaction reference (inserted: ${res.inserted}).`
          : `Recorded counter POS sale (tx #${res.transaction_ids.join(', ')}). Re-run weekly forecasts after week close to refresh predictions.`,
      });
      setSaleForm(prev => ({ ...prev, quantity_sold: '', external_tx_ref: '' }));
      await loadCoreData(true);
      if (selectedMedicineId) await loadMedicineDetail(selectedMedicineId);
    } catch (err) {
      setFeedback({ type: 'error', text: err.message || 'Failed to record counter sale.' });
    } finally {
      setSubmittingSale(false);
    }
  };

  const filteredItems = useMemo(() => {
    const items = summary?.items || [];
    const q = searchQuery.trim().toLowerCase();
    return items.filter(item => {
      if (tierFilter !== 'all' && item.fallback_tier !== tierFilter) return false;
      if (q && !item.medicine_name.toLowerCase().includes(q) && !item.category.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [summary, searchQuery, tierFilter]);

  const chartSeries = useMemo(() => {
    if (!detail) return [];
    const points = (detail.historical_weekly_sales || []).map(pt => ({
      week: pt.week_start,
      actual: Number(pt.quantity_sold),
      operational1w: null,
      planning: null,
    }));
    const h1 = detail.operational_forecast_1w;
    if (h1 && h1.predicted_qty !== null && h1.predicted_qty !== undefined) {
      const val = Number(Number(h1.predicted_qty).toFixed(2));
      points.push({
        week: `${h1.target_week_start} (h=1)`,
        actual: null,
        operational1w: val,
        planning: val,
      });
    }
    for (const pl of detail.planning_forecasts_2_to_8w || []) {
      if (pl.predicted_qty === null || pl.predicted_qty === undefined) continue;
      points.push({
        week: `${pl.target_week_start} (h=${pl.horizon_weeks})`,
        actual: null,
        operational1w: null,
        planning: Number(Number(pl.predicted_qty).toFixed(2)),
      });
    }
    return points;
  }, [detail]);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-gray-500 dark:text-gray-400">Loading TSB demand forecasting workspace...</div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-red-500 dark:text-red-400">Error: {error}</div>
      </div>
    );
  }

  const run = summary?.latest_run;
  const breakdown = summary?.breakdown || {
    medicines_evaluated: 0,
    tsb_primary_count: 0,
    fallback_count: 0,
    insufficient_history_count: 0,
  };

  return (
    <div className="space-y-5">
      {/* Header & Role-Aware Controls */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-bold text-gray-800 dark:text-white">Weekly Demand Forecasting</h1>
            <Badge variant="blue">
              TSB • α={run ? Number(run.alpha).toFixed(2) : '0.20'}, β={run ? Number(run.beta).toFixed(2) : '0.20'} • {run?.model_version || 'biosysflow_tsb_v1'}
            </Badge>
          </div>
          <p className="text-sm text-gray-500 dark:text-gray-400 mt-1">
            {run
              ? `Latest run origin week: ${run.forecast_origin_week_start} (history cutoff ${run.historical_cutoff_date}) · Live Production (${summary?.currency || 'INR'} ₹)`
              : `No forecast run generated yet · Live Production (${summary?.currency || 'INR'} ₹)`}
          </p>
        </div>

        {isAdmin && (
          <div className="flex flex-wrap gap-2">
            <button
              onClick={handleGenerate}
              disabled={generating}
              className="btn-primary disabled:opacity-60"
            >
              {generating ? <RefreshCw size={15} className="animate-spin" /> : <Play size={15} />}
              {generating ? 'Generating...' : 'Generate Weekly Forecasts'}
            </button>
            <button
              onClick={handleEvaluate}
              disabled={evaluating}
              className="btn-secondary disabled:opacity-60"
            >
              {evaluating ? <RefreshCw size={15} className="animate-spin" /> : <CheckCircle2 size={15} />}
              {evaluating ? 'Evaluating...' : 'Evaluate Closed Weeks'}
            </button>
          </div>
        )}
      </div>

      {/* Feedback toast */}
      {feedback && (
        <div
          className={`flex items-start justify-between gap-3 p-3.5 rounded-xl border text-xs ${
            feedback.type === 'error'
              ? 'bg-red-50 border-red-200 text-red-700 dark:bg-red-900/20 dark:border-red-800 dark:text-red-300'
              : 'bg-green-50 border-green-200 text-green-800 dark:bg-green-900/20 dark:border-green-800 dark:text-green-300'
          }`}
        >
          <span>{feedback.text}</span>
          <button onClick={() => setFeedback(null)} className="font-semibold underline">Dismiss</button>
        </div>
      )}

      {/* Mandatory Data Boundary Disclaimer */}
      <div className="flex items-start gap-2.5 p-3.5 rounded-xl border border-blue-200 bg-blue-50/70 dark:bg-blue-900/20 dark:border-blue-800/50 text-xs text-blue-900 dark:text-blue-200">
        <AlertCircle size={16} className="flex-shrink-0 mt-0.5 text-blue-600 dark:text-blue-400" />
        <p>{summary?.data_disclaimer}</p>
      </div>

      {/* Coverage KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <KPICard
          icon={<Brain size={20} />}
          label="Primary TSB (≥8w)"
          value={breakdown.tsb_primary_count}
          sub={`of ${breakdown.medicines_evaluated} medicines evaluated`}
          color="green"
          delay={0}
        />
        <KPICard
          icon={<Activity size={20} />}
          label="Fallback MA4 / Mean"
          value={breakdown.fallback_count}
          sub="1–7 active weeks or stability guard"
          color="blue"
          delay={0.05}
        />
        <KPICard
          icon={<ShieldAlert size={20} />}
          label="Insufficient History"
          value={breakdown.insufficient_history_count}
          sub="Rendered as N/A (never 0)"
          color="amber"
          delay={0.1}
        />
        <KPICard
          icon={<Calendar size={20} />}
          label="Operational Horizon"
          value="Week 1 (Mon–Sun)"
          sub={run ? `Origin: ${run.forecast_origin_week_start}` : 'Awaiting first run'}
          color="purple"
          delay={0.15}
        />
      </div>

      {/* Medicine Forecast Explorer + Detail Trajectory */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <SectionCard
          title="Medicine Forecasts (h = 1 Operational)"
          className="xl:col-span-5"
          action={<span className="text-xs text-gray-400">{filteredItems.length} shown</span>}
        >
          <div className="flex flex-col sm:flex-row gap-2 mb-3">
            <div className="relative flex-1">
              <Search size={14} className="absolute left-3 top-2.5 text-gray-400" />
              <input
                type="text"
                placeholder="Search medicine or category..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="input-field pl-8"
              />
            </div>
            <select
              value={tierFilter}
              onChange={(e) => setTierFilter(e.target.value)}
              className="input-field sm:w-44"
            >
              <option value="all">All tiers</option>
              <option value="tier_0_primary_tsb">Primary TSB (≥8w)</option>
              <option value="tier_1_ma4_short_history">MA4 (4–7w)</option>
              <option value="tier_1_ma4_safety_fallback">MA4 Safety Guard</option>
              <option value="tier_2_short_history_mean">Short Mean (1–3w)</option>
              <option value="tier_3_null_insufficient">Insufficient History (N/A)</option>
            </select>
          </div>

          {filteredItems.length === 0 ? (
            <div className="text-center py-10 text-sm text-gray-500 dark:text-gray-400">
              {run
                ? 'No medicines match the selected filter.'
                : 'No weekly forecasts have been generated yet. Record POS/online sales and ask an Admin to run Generate Weekly Forecasts.'}
            </div>
          ) : (
            <div className="max-h-[420px] overflow-y-auto divide-y divide-gray-100 dark:divide-gray-700/60 pr-1">
              {filteredItems.map((item) => {
                const isSelected = Number(selectedMedicineId) === Number(item.medicine_id);
                const tierInfo = TIER_META[item.fallback_tier] || { label: item.fallback_tier, variant: 'gray' };
                const isInsufficient = item.predicted_qty === null || item.predicted_qty === undefined || item.fallback_tier === 'tier_3_null_insufficient';
                return (
                  <button
                    key={item.medicine_id}
                    type="button"
                    onClick={() => setSelectedMedicineId(item.medicine_id)}
                    className={`w-full text-left p-3 rounded-xl transition-colors ${
                      isSelected
                        ? 'bg-blue-50/90 dark:bg-blue-900/30 border border-blue-200 dark:border-blue-700/60'
                        : 'hover:bg-gray-50 dark:hover:bg-gray-700/40'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <p className="text-sm font-semibold text-gray-800 dark:text-gray-100">{item.medicine_name}</p>
                        <p className="text-xs text-gray-400">
                          {item.category} · {formatInr(item.unit_price_inr)} · Span: {item.observed_span_weeks}w
                        </p>
                      </div>
                      <Badge variant={tierInfo.variant}>{tierInfo.label}</Badge>
                    </div>
                    <div className="flex items-center justify-between mt-2 text-xs">
                      <span className="text-gray-500 dark:text-gray-400">
                        h=1 Target ({item.target_week_start})
                      </span>
                      <span className={`font-semibold ${isInsufficient ? 'text-gray-500 italic' : 'text-blue-600 dark:text-blue-400'}`}>
                        {isInsufficient ? 'Insufficient History (N/A)' : formatUnits(item.predicted_qty)}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </SectionCard>

        {/* Selected Medicine Trajectory & Planning Horizon */}
        <SectionCard
          title={detail ? `${detail.medicine_name} — Weekly Demand & Planning Trajectory` : 'Medicine Forecast Explorer'}
          className="xl:col-span-7"
          action={
            detail?.fallback_tier ? (
              <Badge variant={(TIER_META[detail.fallback_tier] || {}).variant || 'gray'}>
                {(TIER_META[detail.fallback_tier] || {}).label || detail.fallback_tier}
              </Badge>
            ) : null
          }
        >
          {detailLoading ? (
            <div className="py-16 text-center text-sm text-gray-500">Loading medicine trajectory...</div>
          ) : !detail ? (
            <div className="py-16 text-center text-sm text-gray-500">
              Select a medicine to inspect its historical weekly dispensing series and TSB projections.
            </div>
          ) : (
            <div className="space-y-4">
              {/* TSB State & Primary h=1 Readout */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
                <div className="p-2.5 rounded-xl bg-gray-50 dark:bg-gray-700/50">
                  <p className="text-gray-400">h=1 Forecast</p>
                  <p className="font-bold text-gray-800 dark:text-white mt-0.5">
                    {formatUnits(detail.operational_forecast_1w?.predicted_qty)}
                  </p>
                </div>
                <div className="p-2.5 rounded-xl bg-gray-50 dark:bg-gray-700/50">
                  <p className="text-gray-400">Observed Span</p>
                  <p className="font-bold text-gray-800 dark:text-white mt-0.5">{detail.observed_span_weeks} weeks</p>
                </div>
                <div className="p-2.5 rounded-xl bg-gray-50 dark:bg-gray-700/50">
                  <p className="text-gray-400">TSB Level State (z)</p>
                  <p className="font-bold text-gray-800 dark:text-white mt-0.5">
                    {detail.tsb_level_state !== null && detail.tsb_level_state !== undefined
                      ? Number(detail.tsb_level_state).toFixed(3)
                      : 'N/A'}
                  </p>
                </div>
                <div className="p-2.5 rounded-xl bg-gray-50 dark:bg-gray-700/50">
                  <p className="text-gray-400">TSB Demand Prob (p)</p>
                  <p className="font-bold text-gray-800 dark:text-white mt-0.5">
                    {detail.tsb_prob_state !== null && detail.tsb_prob_state !== undefined
                      ? Number(detail.tsb_prob_state).toFixed(3)
                      : 'N/A'}
                  </p>
                </div>
              </div>

              {/* Recharts Trajectory Chart */}
              {chartSeries.length === 0 ? (
                <div className="py-12 text-center text-sm text-gray-500 dark:text-gray-400 border border-dashed border-gray-200 dark:border-gray-700 rounded-xl">
                  Insufficient History (N/A) — no complete Monday–Sunday sales weeks recorded for this medicine yet.
                </div>
              ) : (
                <ResponsiveContainer width="100%" height={240}>
                  <ComposedChart data={chartSeries} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
                    <XAxis dataKey="week" tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} />
                    <YAxis tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} axisLine={false} />
                    <Tooltip formatter={(val) => (val !== null && val !== undefined ? `${Number(val).toFixed(2)} units` : '—')} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="actual" fill="#93c5fd" radius={[4, 4, 0, 0]} name="Historical Weekly Sales" />
                    <Line
                      type="monotone"
                      dataKey="operational1w"
                      stroke="#2563eb"
                      strokeWidth={3}
                      dot={{ r: 5, fill: '#2563eb' }}
                      name="h=1 Operational Forecast"
                      connectNulls={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="planning"
                      stroke="#8b5cf6"
                      strokeWidth={2}
                      strokeDasharray="5 5"
                      dot={{ r: 3, fill: '#8b5cf6' }}
                      name="h=2..8 Directional Planning"
                      connectNulls
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              )}

              {/* Mandatory 38.05% Fixed-Origin Planning Limitation Notice */}
              <div className="flex items-start gap-2 p-3 rounded-xl border border-amber-200 bg-amber-50/80 dark:bg-amber-900/20 dark:border-amber-800/50 text-xs text-amber-900 dark:text-amber-200">
                <ShieldAlert size={15} className="flex-shrink-0 mt-0.5 text-amber-600" />
                <p>{detail.planning_limitation_notice}</p>
              </div>

              {/* Post-Close Evaluation History */}
              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-gray-500 dark:text-gray-400 mb-2">
                  Post-Close Evaluation History
                </h4>
                {(!detail.evaluations || detail.evaluations.length === 0) ? (
                  <p className="text-xs text-gray-400 italic">
                    No closed target weeks have been evaluated for this medicine yet.
                  </p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="border-b border-gray-100 dark:border-gray-700">
                          <th className="table-th py-2">Target Week</th>
                          <th className="table-th py-2">Horizon</th>
                          <th className="table-th py-2">Predicted</th>
                          <th className="table-th py-2">Actual</th>
                          <th className="table-th py-2">Signed Error</th>
                          <th className="table-th py-2">Abs Error</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-100 dark:divide-gray-700/60">
                        {detail.evaluations.map(ev => (
                          <tr key={ev.id}>
                            <td className="table-td py-2 text-xs">{ev.target_week_start}</td>
                            <td className="table-td py-2 text-xs">h={ev.horizon_weeks}</td>
                            <td className="table-td py-2 text-xs">{Number(ev.predicted_qty).toFixed(2)}</td>
                            <td className="table-td py-2 text-xs">{Number(ev.actual_qty).toFixed(2)}</td>
                            <td className="table-td py-2 text-xs">{Number(ev.signed_error).toFixed(2)}</td>
                            <td className="table-td py-2 text-xs font-medium">{Number(ev.abs_error).toFixed(2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}
        </SectionCard>
      </div>

      {/* Counter POS Entry & Unified Sales Ledger Feed (Admin & Pharmacist) */}
      {canRecordSales && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <SectionCard
            title={<span className="flex items-center gap-2"><PlusCircle size={16} className="text-blue-600" /> Record Counter POS Sale</span>}
            className="lg:col-span-5"
          >
            <form onSubmit={handleRecordSale} className="space-y-3 text-xs">
              <div>
                <label className="block font-medium text-gray-600 dark:text-gray-300 mb-1">Medicine</label>
                <select
                  value={saleForm.medicine_id}
                  onChange={(e) => handleSaleMedicineChange(e.target.value)}
                  className="input-field"
                  required
                >
                  <option value="">Select medicine...</option>
                  {medicines.map(m => (
                    <option key={m.id} value={m.id}>
                      {m.medicine_name} ({m.category})
                    </option>
                  ))}
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block font-medium text-gray-600 dark:text-gray-300 mb-1">Quantity Sold</label>
                  <input
                    type="number"
                    min="0.01"
                    step="any"
                    value={saleForm.quantity_sold}
                    onChange={(e) => setSaleForm(p => ({ ...p, quantity_sold: e.target.value }))}
                    placeholder="e.g. 12"
                    className="input-field"
                    required
                  />
                </div>
                <div>
                  <label className="block font-medium text-gray-600 dark:text-gray-300 mb-1">Unit Price (₹ INR)</label>
                  <input
                    type="number"
                    min="0"
                    step="0.01"
                    value={saleForm.unit_price}
                    onChange={(e) => setSaleForm(p => ({ ...p, unit_price: e.target.value }))}
                    placeholder="₹"
                    className="input-field"
                  />
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block font-medium text-gray-600 dark:text-gray-300 mb-1">Sale Date</label>
                  <input
                    type="date"
                    value={saleForm.sale_date}
                    onChange={(e) => setSaleForm(p => ({ ...p, sale_date: e.target.value }))}
                    className="input-field"
                    required
                  />
                </div>
                <div>
                  <label className="block font-medium text-gray-600 dark:text-gray-300 mb-1">Channel</label>
                  <select
                    value={saleForm.source_channel}
                    onChange={(e) => setSaleForm(p => ({ ...p, source_channel: e.target.value }))}
                    className="input-field"
                  >
                    <option value="pos_counter">Counter POS (pos_counter)</option>
                    <option value="pos_import">Batch POS Import (pos_import)</option>
                  </select>
                </div>
              </div>
              <div>
                <label className="block font-medium text-gray-600 dark:text-gray-300 mb-1">
                  External Receipt Ref (optional duplicate guard)
                </label>
                <input
                  type="text"
                  maxLength={64}
                  value={saleForm.external_tx_ref}
                  onChange={(e) => setSaleForm(p => ({ ...p, external_tx_ref: e.target.value }))}
                  placeholder="e.g. POS-BILL-2026-001"
                  className="input-field"
                />
              </div>
              <button type="submit" disabled={submittingSale} className="btn-primary w-full justify-center disabled:opacity-60">
                {submittingSale ? 'Recording...' : 'Record Sale into Ledger'}
              </button>
            </form>
          </SectionCard>

          <SectionCard
            title={<span className="flex items-center gap-2"><ClipboardList size={16} className="text-purple-600" /> Recent Sales Ledger</span>}
            className="lg:col-span-7"
            action={<span className="text-xs text-gray-400">{recentSales.length} latest rows</span>}
          >
            {recentSales.length === 0 ? (
              <div className="py-12 text-center text-sm text-gray-500 dark:text-gray-400">
                No sales ledger transactions recorded yet. Record counter POS sales or confirm online orders to populate weekly history.
              </div>
            ) : (
              <div className="max-h-[320px] overflow-y-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-gray-100 dark:border-gray-700">
                      <th className="table-th py-2">Date</th>
                      <th className="table-th py-2">Medicine</th>
                      <th className="table-th py-2">Qty</th>
                      <th className="table-th py-2">Unit Price</th>
                      <th className="table-th py-2">Channel</th>
                      <th className="table-th py-2">Ref / Order</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-100 dark:divide-gray-700/60">
                    {recentSales.map(tx => {
                      const ch = CHANNEL_BADGE[tx.source_channel] || { label: tx.source_channel, variant: 'gray' };
                      return (
                        <tr key={tx.id}>
                          <td className="table-td py-2 text-xs whitespace-nowrap">{tx.sale_date}</td>
                          <td className="table-td py-2 text-xs font-medium">{tx.medicine_name}</td>
                          <td className="table-td py-2 text-xs">{tx.quantity_sold}</td>
                          <td className="table-td py-2 text-xs">{formatInr(tx.unit_price)}</td>
                          <td className="table-td py-2 text-xs">
                            <Badge variant={ch.variant}>{ch.label}</Badge>
                          </td>
                          <td className="table-td py-2 text-xs text-gray-400">
                            {tx.source_order_id ? `Order #${tx.source_order_id}` : (tx.external_tx_ref || '—')}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </SectionCard>
        </div>
      )}
    </div>
  );
}

import { useState, useEffect } from 'react';
import {
  AreaChart, Area, BarChart, Bar, LineChart, Line,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell
} from 'recharts';
import { Download, Printer, BarChart3, Package, Recycle, Target, FlaskConical, AlertCircle } from 'lucide-react';
import { SectionCard, KPICard, Badge } from '../components/ui';
import { lossCategoryColor, SUPPLIER_COLOR, SUPPLIER_TRACK_CLASS } from '../utils/uiHelpers';
import { api, getForecastSummary, getResearchBenchmarks } from '../services/api';

export default function Reports() {
  const [analytics, setAnalytics] = useState(null);
  const [benchmarks, setBenchmarks] = useState(null);
  const [forecastSummary, setForecastSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const lossByCategory = analytics?.loss_by_category || [];
useEffect(() => {
  // Hide navbar/sidebar on print
  const style = document.createElement('style');
  style.innerHTML = `
    @media print {
      nav, aside, .sidebar, .navbar, header, button {
        display: none !important;
      }
      body { margin: 0; padding: 0; }
      .space-y-5 { max-width: 100%; }
    }
  `;
  document.head.appendChild(style);
}, []);
  useEffect(() => {
    Promise.all([
      api.get('/analytics'),
      getResearchBenchmarks().catch(() => null),
      getForecastSummary().catch(() => null),
    ])
      .then(([analyticsData, benchmarkData, fcSummaryData]) => {
        setAnalytics(analyticsData);
        setBenchmarks(benchmarkData);
        setForecastSummary(fcSummaryData);
      })
      .catch(err => setError(err.message || 'Could not load analytics data'))
      .finally(() => setLoading(false));
  }, []);

  // Use analytics data
  const salesData = (analytics?.monthly_trends || [])
    .filter(t => Number.isFinite(Number(t.value)))
    .map(t => ({
      month: t.month,
      sales: Number(t.value) > 0 ? Number(t.value) : null
    }));

  const categoryDemand = analytics?.category_distribution || [];
  const inventoryHealth = analytics?.stock_status_distribution || [];
  const supplierPerf = analytics?.supplier_performance || [];

  // Calculate KPIs
  const totalSales = salesData.reduce((sum, s) => sum + (s.sales || 0), 0);
  const totalMedicines = categoryDemand.reduce((sum, c) => sum + c.count, 0);
  const criticalStock = inventoryHealth.find(i => {
    const n = (i.name || '').toLowerCase();
    return n === 'red' || n.includes('critical');
  })?.value || 0;

  const handlePrint = () => {
    window.dispatchEvent(new Event("resize"));

    setTimeout(() => {
        window.print();
    }, 500);
};

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-gray-500 dark:text-gray-400">Loading analytics data...</div>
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

  return (
    <div id="print-report" className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-800 dark:text-white">Reports & Analytics</h1>
          <p className="text-sm text-gray-500 mt-0.5">Comprehensive inventory intelligence</p>
        </div>
        <div className="flex gap-2">
          <button onClick={handlePrint} className="btn-secondary"><Printer size={14} />Print</button>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <KPICard icon={<BarChart3 size={20} />} label="Dispensed Units" value={`${totalSales.toLocaleString('en-IN')} units`} sub="Recorded sales ledger" color="blue" delay={0} />
        <KPICard icon={<Package size={20} />} label="Total Medicines" value={totalMedicines} sub="Registered" color="cyan" delay={0.05} />
        <KPICard icon={<Recycle size={20} />} label="Critical Stock" value={criticalStock} sub="Needs attention" color="amber" delay={0.1} />
        <KPICard icon={<Target size={20} />} label="Active Suppliers" value={supplierPerf.length} sub="Registered" color="purple" delay={0.15} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <SectionCard title="Sales Trend">
          {salesData.length === 0 ? (
            <div className="text-center py-12 text-gray-500 dark:text-gray-400">
              No sales data available.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={210}>
              <AreaChart data={salesData} margin={{ top: 5, right: 5, bottom: 0, left: 0 }}>
                <defs>
                  <linearGradient id="gSalesRep" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.25} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                <XAxis dataKey="month" tick={{ fontSize: 11, fill: '#9ca3af' }} tickLine={false} />
                <YAxis tickFormatter={v => `${v} u`} tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} axisLine={false} />
                <Tooltip formatter={v => (v !== null && v !== undefined ? `${Number(v).toLocaleString('en-IN')} units` : '—')} />
                <Area type="monotone" dataKey="sales" stroke="#3b82f6" strokeWidth={2} fill="url(#gSalesRep)" name="Dispensed Units" connectNulls />
              </AreaChart>
            </ResponsiveContainer>
          )}
        </SectionCard>

        <SectionCard title="Potential Loss by Category">
                  {lossByCategory.length === 0 ? (
                    <div className="text-center py-12 text-gray-500 dark:text-gray-400">
                      No expiry data available.
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height={220}>
          <BarChart
            data={lossByCategory}
            margin={{ top: 10, right: 20, left: 20, bottom: 30 }}
          >
            <CartesianGrid strokeDasharray="3 3" />
        
            <XAxis
              dataKey="category"
              angle={-20}
              textAnchor="end"
              interval={0}
              tick={{ fontSize: 11 }}
            />
        
            <YAxis
              tickFormatter={(v) => `₹${(v / 1000).toFixed(0)}k`}
            />
        
            <Tooltip
              formatter={(value) => [
                `₹${Number(value).toLocaleString()}`,
                "Potential Loss"
              ]}
            />
        
            <Bar dataKey="loss" radius={[4, 4, 0, 0]}>
              {lossByCategory.map((entry, index) => (
                <Cell
                  key={index}
                  fill={lossCategoryColor(entry.category, index)}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
                  )}
                </SectionCard>
        <SectionCard title="Inventory Health Distribution">
          {inventoryHealth.length === 0 ? (
            <div className="text-center py-12 text-gray-500 dark:text-gray-400">
              No inventory data available.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={inventoryHealth} margin={{ top: 0, right: 5, bottom: 0, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#9ca3af' }} tickLine={false} />
                <YAxis tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} axisLine={false} />
                <Tooltip />
                <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                  {inventoryHealth.map((e, i) => <Cell key={i} fill={e.color} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </SectionCard>

        <SectionCard title="Supplier Performance">
          {supplierPerf.length === 0 ? (
            <div className="text-center py-12 text-gray-500 dark:text-gray-400">
              No supplier data available.
            </div>
          ) : (
            <div className="space-y-3 pt-1">
              {supplierPerf.map((s, i) => (
                <div key={i}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="font-medium text-gray-700 dark:text-gray-300">{s.supplier_name}</span>
                    <span className="text-gray-400">{s.reliability.toFixed(1)}% reliability</span>
                  </div>
                  <div className={`h-2 ${SUPPLIER_TRACK_CLASS} rounded-full overflow-hidden`}>
                    <div className="h-full rounded-full transition-all" style={{ width: `${s.reliability}%`, backgroundColor: SUPPLIER_COLOR }} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </SectionCard>
      </div>

      {/* Forecasting & Offline Research Benchmark (Phase 3D.1 Mendeley Reference) */}
      <SectionCard
        title={<span className="flex items-center gap-2"><FlaskConical size={18} className="text-purple-600" /> Forecasting &amp; Offline Research Benchmark</span>}
        action={<Badge variant="medium">Offline 2015 Mendeley Benchmark (IDR) · Not Live INR</Badge>}
      >
        {!benchmarks ? (
          <div className="py-8 text-center text-sm text-gray-500 dark:text-gray-400">
            Phase 3D.1 research benchmark metrics unavailable.
          </div>
        ) : (
          <div className="space-y-4">
            <div className="flex items-start gap-2.5 p-3 rounded-xl border border-amber-200 bg-amber-50/70 dark:bg-amber-900/20 dark:border-amber-800/50 text-xs text-amber-900 dark:text-amber-200">
              <AlertCircle size={15} className="flex-shrink-0 mt-0.5 text-amber-600" />
              <p>
                <strong>{benchmarks.dataset_name}</strong> (DOI: {benchmarks.dataset_doi}, {benchmarks.dataset_year}, currency: {benchmarks.benchmark_currency}) — {benchmarks.disclaimer}
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
              <div className="p-3 rounded-xl border border-green-200 bg-green-50/60 dark:bg-green-900/20 dark:border-green-800/50">
                <p className="text-gray-500 dark:text-gray-400">Selected Production Model</p>
                <p className="text-sm font-bold text-gray-800 dark:text-white mt-0.5">TSB (α=0.20, β=0.20)</p>
                <p className="text-green-700 dark:text-green-400 mt-1">
                  CV WAPE: {benchmarks.selected_production_model?.cv_wape_pct?.toFixed(2)}% · Friedman #{benchmarks.statistical_summary?.tsb_friedman_avg_rank?.toFixed(2)}
                </p>
                <p className="text-gray-500 mt-0.5">
                  Wilcoxon-Holm wins: {benchmarks.statistical_summary?.tsb_wilcoxon_holm_wins}/{benchmarks.statistical_summary?.tsb_wilcoxon_holm_total_challengers}
                </p>
              </div>

              <div className="p-3 rounded-xl border border-blue-200 bg-blue-50/60 dark:bg-blue-900/20 dark:border-blue-800/50">
                <p className="text-gray-500 dark:text-gray-400">Best ML Challenger</p>
                <p className="text-sm font-bold text-gray-800 dark:text-white mt-0.5">Random Forest</p>
                <p className="text-blue-700 dark:text-blue-400 mt-1">
                  CV WAPE: {benchmarks.best_ml_challenger?.cv_wape_pct?.toFixed(2)}%
                </p>
                <p className="text-gray-500 mt-0.5">
                  TSB vs RF Holm p={benchmarks.statistical_summary?.tsb_vs_random_forest?.holm_p_value}
                </p>
              </div>

              <div className="p-3 rounded-xl border border-purple-200 bg-purple-50/60 dark:bg-purple-900/20 dark:border-purple-800/50">
                <p className="text-gray-500 dark:text-gray-400">COPRAS Efficiency Winner</p>
                <p className="text-sm font-bold text-gray-800 dark:text-white mt-0.5">Croston Classic</p>
                <p className="text-purple-700 dark:text-purple-400 mt-1">
                  COPRAS Utility: {benchmarks.copras_winner?.copras_utility_pct?.toFixed(1)}%
                </p>
                <p className="text-gray-500 mt-0.5">
                  CV WAPE: {benchmarks.copras_winner?.cv_wape_pct?.toFixed(2)}% (rank ≠ sig.)
                </p>
              </div>

              <div className="p-3 rounded-xl border border-gray-200 bg-gray-50/80 dark:bg-gray-700/40 dark:border-gray-600/50">
                <p className="text-gray-500 dark:text-gray-400">Live BioSysFlow Run ({forecastSummary?.currency || 'INR'})</p>
                <p className="text-sm font-bold text-gray-800 dark:text-white mt-0.5">
                  {forecastSummary?.latest_run ? `Origin ${forecastSummary.latest_run.forecast_origin_week_start}` : 'Not Generated Yet'}
                </p>
                <p className="text-gray-600 dark:text-gray-300 mt-1">
                  {forecastSummary?.latest_run
                    ? `${forecastSummary.breakdown?.tsb_primary_count ?? 0} TSB · ${forecastSummary.breakdown?.fallback_count ?? 0} Fallback · ${forecastSummary.breakdown?.insufficient_history_count ?? 0} N/A`
                    : 'Run Generate Weekly Forecasts in /forecast'}
                </p>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-gray-100 dark:border-gray-700">
                    <th className="table-th py-2">CV Rank</th>
                    <th className="table-th py-2">Model</th>
                    <th className="table-th py-2">Family</th>
                    <th className="table-th py-2">CV WAPE (%)</th>
                    <th className="table-th py-2">CV MASE</th>
                    <th className="table-th py-2">Friedman Rank</th>
                    <th className="table-th py-2">COPRAS Rank</th>
                    <th className="table-th py-2">Holdout 1w / 8w WAPE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100 dark:divide-gray-700/60">
                  {(benchmarks.models || []).slice(0, 8).map(m => (
                    <tr key={m.model} className={m.model === 'tsb' ? 'bg-green-50/50 dark:bg-green-900/10 font-medium' : ''}>
                      <td className="table-td py-2 text-xs">#{m.rank_cv_wape}</td>
                      <td className="table-td py-2 text-xs">{m.display_name}</td>
                      <td className="table-td py-2 text-xs">{m.model_type} · {m.family}</td>
                      <td className="table-td py-2 text-xs">{Number(m.cv_wape_pct).toFixed(2)}%</td>
                      <td className="table-td py-2 text-xs">{Number(m.cv_mase).toFixed(4)}</td>
                      <td className="table-td py-2 text-xs">{m.friedman_avg_rank !== null ? Number(m.friedman_avg_rank).toFixed(2) : '—'}</td>
                      <td className="table-td py-2 text-xs">{m.copras_rank !== null ? `#${m.copras_rank}` : '—'}</td>
                      <td className="table-td py-2 text-xs">
                        {m.holdout_roll_1w_wape_pct !== null ? `${Number(m.holdout_roll_1w_wape_pct).toFixed(2)}%` : '—'} / {m.holdout_fix_8w_wape_pct !== null ? `${Number(m.holdout_fix_8w_wape_pct).toFixed(2)}%` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </SectionCard>
    </div>
  );
}
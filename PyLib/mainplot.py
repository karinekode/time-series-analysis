import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import re

_PLOT_COLORS = [
    '#1f77b4', '#2ca02c', '#f7b6d2', '#9edae5', '#dbdb8d', '#17becf', '#e377c2',
    '#c7c7c7', '#ff7f0e', '#7f7f7f', '#c49c94', '#9467bd', '#ff9896', '#bcbd22',
    '#d62728', '#c5b0d5', '#98df8a', '#ffbb78', '#8c564b', '#aec7e8'
]


def prepare_plot(n, colors, lwds, labels):
    if n == 1: return {'colors': ['black'], 'lwds': [1.0], 'labels': [None]}
    if lwds is not None:
        if isinstance(lwds, (int, float)):
            lwds = [lwds] * n
        elif len(lwds) < n:
            lwds = lwds[0] * n
        else:
            lwds = lwds[:n]
    else:
        lwds = [1.0] * n
    if colors is not None:
        if isinstance(colors, str):
            colors = [colors] * n
        else:
            colors = colors[:n]
    else:
        colors = _PLOT_COLORS[:n]
    if labels:
        if isinstance(labels, str):
            labels = [f"{labels} {i + 1}" for i in range(n)]
        else:
            labels = labels[:n]
    else:
        labels = [f'Series {i + 1}' for i in range(n)]
    return {
        'colors': colors,
        'lwds': lwds,
        'labels': labels,
    }


def overlay_plot(data,
                 title="", xlab="Time", ylab="",
                 colors=None, lwds=None, figsize=(16, 6),
                 legend_labels=None, isTS=True, **kwargs):
    fig, ax = plt.subplots(figsize=figsize)
    n = len(data)
    ax.set_title(title)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    if 'ylim' in kwargs:
        ax.set_ylim(kwargs['ylim'])
        kwargs.pop('ylim', None)
    plot_config = prepare_plot(n, colors, lwds, legend_labels)

    for idx in range(len(data)):
        plot_kwargs = {
            'color': plot_config['colors'][idx],
            'linewidth': plot_config['lwds'][idx],
            'label': plot_config['labels'][idx],
        }
        plot_kwargs.update(kwargs)
        if isTS:
            if idx == 0 and len(data) > 1: plot_kwargs['linewidth'] = 0.5
            tsData = data[idx]
            if isinstance(tsData, pd.DataFrame) and 'ts' in tsData.columns:
                ax.plot(pd.to_datetime(tsData.index), tsData['ts'], **plot_kwargs)
            elif isinstance(tsData, pd.Series) or (isinstance(tsData, pd.DataFrame) and tsData.shape[1] == 1):
                ax.plot(pd.to_datetime(tsData.index), tsData, **plot_kwargs)
            else:
                raise ValueError("data must be Pandas Series or Pandas DataFrame with 'ts' column")
        else:
            ax.plot(data[idx].to_list(), **plot_kwargs)
    if n > 1:
        plt.legend()
    plt.show()


def split_plot(layout=(1, 1), figsize=(16, 6), **kwargs):
    nrow, ncol = layout
    _, axs = plt.subplots(nrow, ncol, figsize=figsize, **kwargs)
    return axs


def dual_plot(dataLeft, dataRight,
              title="", xlab="Time", ylab=("Left", "Right"),
              colors=None, lwds=None, figsize=(16, 6),
              legend_labels=None, isTS=True, **kwargs):
    generalData = dataLeft + dataRight
    splitIdx = len(dataLeft)
    plot_config = prepare_plot(len(generalData), colors, lwds, legend_labels)
    
    fig, axLeft = plt.subplots(figsize=figsize)
    axLeft.set_title(title)
    axLeft.set_xlabel(xlab)
    axLeft.set_ylabel(ylab[0])
    axRight = axLeft.twinx()
    axRight.set_ylabel(ylab[1])
    lines = []

    for idx in range(len(generalData)):
        plot_kwargs = {
            'color': plot_config['colors'][idx],
            'linewidth': plot_config['lwds'][idx],
            'label': plot_config['labels'][idx],
        }
        plot_kwargs.update(kwargs)
        currAx = axLeft if idx < splitIdx else axRight
        if isTS:
            aLine, = currAx.plot(pd.to_datetime(generalData[idx].index), generalData[idx]['ts'], **plot_kwargs)
        else:
            aLine, = currAx.plot(generalData[idx].to_list(), **plot_kwargs)
        lines.append(aLine)
    
    axLeft.legend(lines, plot_config['labels'])
    plt.show()

def forecast_plot(
    originalData, forecastData,
    offset=-1, displayInterval=True, figsize=(16, 6),
    title="", xlab="Time", ylab="", colors=None, legend_labels=None):
    
    n_series = len(forecastData)
    first_forecast_series_name = list(forecastData.keys())[0]
    forecast_length = len(forecastData[first_forecast_series_name]['pred'])

    if offset < 0:
        offset = forecast_length * 2

    # Set Colors
    if colors is None:
        if n_series == 1:
            colors = ['red']
        else:
            colors = _PLOT_COLORS

    elif len(colors) != n_series:
        raise ValueError("Number of colors must match number of series in forecastData.")

    # Set Legend Labels
    final_legend_labels = ["Observed"]
    if legend_labels is None:
        final_legend_labels.extend([aKey for aKey in forecastData.keys()])
    elif len(legend_labels) != n_series:
        raise ValueError("The number of legend labels must be equal to the number of series in forecastData.")
    else:
        final_legend_labels.extend(legend_labels)

    originalTS = originalData.iloc[-offset:]['ts'] if isinstance(originalData, pd.DataFrame) else originalData.iloc[-offset:]

    ymin = originalTS.min()
    ymax = originalTS.max()

    for _, aDict in forecastData.items():
        if displayInterval:
            ymin = min(ymin, aDict['lb']['ts'].min()) if isinstance(aDict['lb'], pd.DataFrame) else min(ymin, aDict['lb'].min())
            ymax = max(ymax, aDict['ub']['ts'].max()) if isinstance(aDict['ub'], pd.DataFrame) else max(ymax, aDict['ub'].max())
        else:
            ymin = min(ymin, aDict['pred']['ts'].min()) if isinstance(aDict['pred'], pd.DataFrame) else min(ymin, aDict['pred'].min())
            ymax = max(ymax, aDict['pred']['ts'].max()) if isinstance(aDict['pred'], pd.DataFrame) else max(ymax, aDict['pred'].max())

    plt.figure(figsize=figsize) 
    ax = plt.gca()

    ax.plot(originalTS.index, originalTS, color='black', linewidth=1, label="Observed")

    for i, (_, aDict) in enumerate(forecastData.items()):
        if isinstance(aDict['pred'], pd.DataFrame):
            forecastIdx = aDict['pred']['ts'].index
            forecastPred = aDict['pred']['ts']
            if displayInterval:
                forecastLb = aDict['lb']['ts']
                forecastUb = aDict['ub']['ts']
        else:
            forecastIdx = aDict['pred'].index
            forecastPred = aDict['pred']
            if displayInterval:
                forecastLb = aDict['lb']
                forecastUb = aDict['ub']
        
        ax.plot(forecastIdx, forecastPred, color=colors[i], linewidth=2, label=final_legend_labels[i+1], marker='o')

        if displayInterval:
            ax.plot(forecastIdx, forecastLb, color=colors[i], linewidth=1, linestyle=':', alpha=0.8)
            ax.plot(forecastIdx, forecastUb, color=colors[i], linewidth=1, linestyle=':', alpha=0.8)
            ax.fill_between(forecastIdx, forecastLb, forecastUb,
                            color=colors[i], alpha=0.1, interpolate=True) 

    ax.set_title(title)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_ylim(ymin, ymax)
    ax.legend(loc='upper left', frameon=False)
    plt.grid(True)
    plt.tight_layout() 
    plt.show()


def compute_label_size(labelCount):
    if labelCount > 50:
        return 12
    elif labelCount > 40:
        return 14
    elif labelCount > 30:
        return 16
    return 18


def metric_plot(metric, metricName, 
                        title="Metric Plot", figsize=(16, 8), 
                        highlight=1, topK=20, displayDoF=False):
    if metricName not in metric.columns:
        raise ValueError("Metric name not found in the data frame")
    metric = metric.sort_values(by=metricName).copy()
    topK = min(topK, len(metric))
    metric = metric.iloc[:topK]
    highlight = min(highlight, topK)
    orderColnames = [col for col in metric.columns if re.search("^(p|d|q|s|P|D|Q)$", col)]
    if len(orderColnames) == 0:
        raise ValueError("No valid order columns found")
    metricVector = metric[metricName].values
    orderLabels = metric[orderColnames].apply(lambda row: f"({','.join(map(str, row))})", axis=1).tolist()
    xlab = f"({','.join(orderColnames)})"
    labelSize = compute_label_size(topK)

    if displayDoF:
        dofColnames = [col for col in metric.columns if re.search("^(p|q|P|Q)$", col)]
        if len(dofColnames) == 0:
            raise ValueError("No valid DoF columns found")
        dofVector = metric[dofColnames].sum(axis=1).values

    fig, ax1 = plt.subplots(figsize=figsize)
    metricIdxList = [idx for idx in range(topK) if idx != highlight - 1]
    p1 = ax1.scatter(metricIdxList, metricVector[metricIdxList], c='black', s=100)
    p2 = ax1.scatter([highlight - 1], [metricVector[highlight - 1]], c='green', s=100)
    
    ax1.set_ylabel(metricName, fontsize=16)
    ax1.set_title(f"{title} Top {topK} {xlab}", fontsize=22)

    ax1.axhline(y=metricVector[highlight - 1], color='green', linestyle='--', lw=0.5)
    ax1.axvline(x=highlight-1, color='gray', linestyle='--', lw=0.5)

    ax1.set_xticks(range(topK))
    ax1.set_xticklabels(orderLabels, rotation=90, ha='center', fontsize=labelSize)
    ax1.tick_params(axis='x', which='major', pad=5)

    handles, labels = [p1, p2], [metricName, f"Min {highlight}"]

    if displayDoF:
        ax2 = ax1.twinx()
        p3 = ax2.scatter(metricIdxList, dofVector[metricIdxList], c='red', s=100, marker='^')
        ax2.scatter([highlight - 1], [dofVector[highlight - 1]], c='green', s=100, marker='^')
        ax2.set_ylabel("Degrees of Freedom", color="red", fontsize=16)
        ax2.axhline(y=dofVector[highlight - 1], color='red', linestyle='--', lw=0.5)
        handles.append(p3)
        labels.append("DoF")

    fig.legend(handles, labels, frameon=False)
    plt.tight_layout()
    plt.show()
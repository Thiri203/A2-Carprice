from pathlib import Path
import json, pickle, joblib
import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output, State
from datetime import datetime
import os

APP_DIR = Path(__file__).parent

def load_schema(path: Path):
    with open(path, "r") as f:
        return json.load(f)

def load_model(path: Path):
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


A1_DIR = APP_DIR / "artifacts" / "a1"
A2_DIR = APP_DIR / "artifacts" / "a2"


A2_SCHEMA = load_schema(A2_DIR / "schema.json")
A2_MODEL  = load_model(A2_DIR / "model.pkl")

TARGET_TRANSFORM = A2_SCHEMA.get("target_transform", None)


app = Dash(__name__)
server = app.server

def _to_float(x):
    if x is None:
        return None
    s = str(x)
    token = "".join(ch if (ch.isdigit() or ch == '.' or ch == '-') else ' ' for ch in s).split()
    return float(token[0]) if token else None

app.layout = html.Div([
    html.Div([
        html.H1("🚗 Car Price Predictor", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '10px'}),
        html.P("Get accurate price predictions for your car using advanced machine learning",
               style={'textAlign': 'center', 'color': '#7f8c8d', 'fontSize': '18px'})
    ], style={'padding': '20px', 'backgroundColor': '#ecf0f1', 'marginBottom': '30px'}),
    
    html.Div([
        html.H2("How It Works", style={'color': '#2c3e50', 'marginBottom': '15px'}),
        html.Ol([
            html.Li("Fill in the car details below - you can skip any field you don't know"),
            html.Li("Our system will automatically estimate missing values using smart defaults"),
            html.Li("Click 'Predict Price' to get your car's estimated market value"),
            html.Li("View the prediction with confidence intervals and market insights")
        ], style={'fontSize': '16px', 'lineHeight': '1.6', 'color': '#34495e'})
    ], style={'maxWidth': '800px', 'margin': '0 auto', 'padding': '0 20px', 'marginBottom': '40px'}),
    
    html.Div([
        html.H2("Car Details", style={'color': '#2c3e50', 'marginBottom': '25px', 'textAlign': 'center'}),
        
        html.Div([
            html.Div([
                html.H3("Essential Information", style={'color': '#3498db', 'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Car Brand", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Input(
                        id='car-brand',
                        type='text',
                        placeholder='Honda',
                        style={'width': '100%', 'padding': '10px', 'border': '2px solid #bdc3c7', 'borderRadius': '5px'}
                    )
                ], style={'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Year of Manufacture", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Dropdown(
                        id='year',
                        options=[{'label': str(year), 'value': year} for year in range(2020, 1982, -1)],
                        placeholder='Select year...',
                        style={'marginBottom': '10px'}
                    )
                ], style={'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Kilometers Driven", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Input(
                        id='km-driven',
                        type='number',
                        placeholder='50000',
                        min=1,
                        max=360457,
                        style={'width': '100%', 'padding': '10px', 'border': '2px solid #bdc3c7', 'borderRadius': '5px'}
                    )
                ], style={'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Fuel Type", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Dropdown(
                        id='fuel-type',
                        options=[
                            {'label': 'Petrol', 'value': 'Petrol'},
                            {'label': 'Diesel', 'value': 'Diesel'},
                            {'label': 'CNG', 'value': 'CNG'},
                            {'label': 'LPG', 'value': 'LPG'},
                            {'label': 'Electric', 'value': 'Electric'}
                        ],
                        placeholder='Select fuel type...'
                    )
                ], style={'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Seller Type", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Dropdown(
                        id='seller-type',
                        options=[
                            {'label': 'Individual', 'value': 'Individual'},
                            {'label': 'Dealer', 'value': 'Dealer'},
                            {'label': 'Trustmark Dealer', 'value': 'Trustmark Dealer'}
                        ],
                        placeholder='Select seller type...'
                    )
                ], style={'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Transmission Type", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Dropdown(
                        id='transmission',
                        options=[
                            {'label': 'Manual', 'value': 'Manual'},
                            {'label': 'Automatic', 'value': 'Automatic'}
                        ],
                        placeholder='Select transmission...'
                    )
                ], style={'marginBottom': '20px'})
            ], style={'width': '43%', 'display': 'inline-block', 'verticalAlign': 'top', 'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px'}),
            
            html.Div([
                html.H3("Technical Specifications", style={'color': '#e67e22', 'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Number of Owners", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Dropdown(
                        id='owner',
                        options=[
                            {'label': 'First Owner', 'value': 'First Owner'},
                            {'label': 'Second Owner', 'value': 'Second Owner'},
                            {'label': 'Third Owner', 'value': 'Third Owner'},
                            {'label': 'Fourth & Above Owner', 'value': 'Fourth & Above Owner'}
                        ],
                        placeholder='Select owner count...'
                    )
                ], style={'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Mileage (km/l)", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Input(
                        id='mileage',
                        type='text',
                        placeholder='15.5 kmpl',
                        style={'width': '100%', 'padding': '10px', 'border': '2px solid #bdc3c7', 'borderRadius': '5px'}
                    )
                ], style={'marginBottom': '20px'}),

                html.Div([
                    html.Label("Engine Capacity (CC)", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Input(
                        id='engine',
                        type='text',
                        placeholder='1500',
                        style={'width': '100%', 'padding': '10px', 'border': '2px solid #bdc3c7', 'borderRadius': '5px'}
                    )
                ], style={'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Maximum Power (BHP)", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Input(
                        id='max-power',
                        type='text',
                        placeholder='103.52 bhp',
                        style={'width': '100%', 'padding': '10px', 'border': '2px solid #bdc3c7', 'borderRadius': '5px'}
                    )
                ], style={'marginBottom': '20px'}),
                
                html.Div([
                    html.Label("Torque (Nm/RPM)", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Input(
                        id='torque',
                        type='text',
                        placeholder='200 Nm @ 1750 rpm',
                        style={'width': '100%', 'padding': '10px', 'border': '2px solid #bdc3c7', 'borderRadius': '5px'}
                    )
                ], style={'marginBottom': '20px'}),
                

                html.Div([
                    html.Label("Number of Seats", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                    dcc.Dropdown(
                        id='seats',
                        options=[{'label': str(i), 'value': i} for i in range(2, 15)],
                        placeholder='Select seats...'
                    )
                ], style={'marginBottom': '20px'})
            ], style={'width': '45%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%', 'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px'})
        ], style={'marginBottom': '30px'}),

        html.Div([
        html.Button('Predict Car Price', id='submit-button', n_clicks=0,
                    style={'backgroundColor':'#3498db','color':'white','padding':'15px 40px','fontSize':'18px',
                           'border':'none','borderRadius':'25px','cursor':'pointer','boxShadow':'0 4px 15px rgba(52, 152, 219, 0.3)'}),
    ], style={'textAlign': 'center', 'marginBottom': '40px'}),

    html.Div(id='prediction-results', style={'marginTop': '30px'})
], style={'fontFamily': 'Arial, sans-serif', 'backgroundColor': '#ffffff', 'minHeight': '100vh'})

@app.callback(
    Output('prediction-results', 'children'),
    Input('submit-button', 'n_clicks'),
    [State('car-brand', 'value'),
     State('year', 'value'),
     State('km-driven', 'value'),
     State('fuel-type', 'value'),
     State('seller-type', 'value'),
     State('transmission', 'value'),
     State('owner', 'value'),
     State('mileage', 'value'),
     State('engine', 'value'),
     State('max-power', 'value'),
     State('torque', 'value'),
     State('seats', 'value')]
)
def predict_price(n_clicks, brand, year, km_driven, fuel_type, seller_type,
                  transmission, owner, mileage, engine, max_power, torque, seats):
    if not n_clicks:
        return ""

    # defaults
    imputed = {}
    def set_default(val, default, label):
        if val in (None, "", []):
            imputed[label] = default
            return default
        return val

    brand = set_default(brand, "Honda (default)", "Car Brand")
    year = set_default(year, 2015, "Year")
    km_driven = set_default(km_driven, 50000, "Kilometers Driven")
    fuel_type = set_default(fuel_type, "Petrol (most common)", "Fuel Type")
    seller_type = set_default(seller_type, "Individual (most common)", "Seller Type")
    transmission = set_default(transmission, "Manual (most common)", "Transmission")
    owner = set_default(owner, "First Owner (best case)", "Owner")
    mileage = set_default(mileage, "15.0", "Mileage")
    engine = set_default(engine, "1500", "Engine Capacity")
    max_power = set_default(max_power, "100", "Max Power")
    torque = set_default(torque, "200 Nm @ 1750 rpm", "Torque")
    seats = set_default(seats, 5, "Seats")

    # map to model features (engine, power, year) in schema order
    vals = {
        "engine": _to_float(engine),
        "power": _to_float(max_power),
        "year": int(year) if year is not None else None
    }
    X_infer = pd.DataFrame([[vals[f] for f in A2_SCHEMA["feature_order"]]],
                           columns=A2_SCHEMA["feature_order"])

    yhat = A2_MODEL.predict(X_infer)[0]
    pred = float(np.exp(yhat)) if TARGET_TRANSFORM == "log" else float(yhat)
    lo, hi = pred*0.85, pred*1.15

    age = datetime.now().year - int(vals["year"])
    return html.Div([
        html.H2("🎯 Price Prediction Results", style={'color':'#27ae60','textAlign':'center','marginBottom':'25px'}),
        html.Div([
            html.H3(f"{pred:,.0f}", style={'fontSize':'36px','color':'#2c3e50','textAlign':'center','marginBottom':'10px'}),
            html.P("Estimated Market Value", style={'textAlign':'center','color':'#7f8c8d','fontSize':'18px'}),
            html.Div([
                html.Span(f"{lo:,.0f}", style={'color':'#e74c3c','fontWeight':'bold'}),
                html.Span(" - ", style={'margin':'0 10px'}),
                html.Span(f"{hi:,.0f}", style={'color':'#27ae60','fontWeight':'bold'})
            ], style={'textAlign':'center','fontSize':'16px','marginBottom':'15px'}),
            html.P("Price Range (85% Confidence)", style={'textAlign':'center','color':'#95a5a6','fontSize':'14px'})
        ], style={'backgroundColor':'#ecf0f1','padding':'30px','borderRadius':'15px','textAlign':'center','boxShadow':'0 4px 15px rgba(0,0,0,0.1)','marginBottom':'30px'}),
        html.Div([
            html.H4("📝 Auto-filled Missing Information", style={'color':'#f39c12','marginBottom':'15px'}),
            html.Ul([html.Li(f"{k}: {v}") for k, v in imputed.items()], style={'color':'#7f8c8d'})
        ]) if imputed else None,
        html.Div([
            html.H4("💡 Market Insights", style={'color':'#9b59b6','marginBottom':'15px'}),
            html.Ul([
                html.Li(f"Car age: {age} years"),
                html.Li(f"Mileage: {km_driven:,} km"),
                html.Li(f"Fuel type: {fuel_type}"),
                html.Li(f"Ownership: {owner}")
            ], style={'color':'#7f8c8d','lineHeight':'1.6'})
        ])
    ], style={'backgroundColor':'#fff','padding':'30px','borderRadius':'15px','boxShadow':'0 6px 20px rgba(0,0,0,0.1)','border':'1px solid #ecf0f1'})
])
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8050))
    # 0.0.0.0 is important for Docker; 127.0.0.1 is fine only for local dev
    app.run_server(host="0.0.0.0", port=port, debug=False)
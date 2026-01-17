"""
Module to visualize geographical distribution on a world map.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pycountry


class WorldMapVisualizer:
    """
    Create world map visualizations showing distribution of people by region.
    """
    
    # Mapping of regions to representative countries for visualization
    REGION_TO_COUNTRIES = {
        'East Asia': ['CHN', 'JPN', 'KOR', 'TWN'],
        'Southeast Asia': ['VNM', 'THA', 'PHL', 'IDN', 'MYS'],
        'South Asia': ['IND', 'PAK', 'BGD', 'NPL', 'LKA'],
        'Asia': ['CHN', 'IND', 'JPN'],
        'Asia (Other)': ['KAZ', 'UZB', 'MNG'],
        'Latin America': ['MEX', 'BRA', 'ARG', 'COL', 'CHL'],
        'Africa': ['NGA', 'ZAF', 'EGY', 'KEN', 'ETH'],
        'Sub-Saharan Africa': ['NGA', 'ZAF', 'KEN', 'GHA'],
        'Europe/North America': ['USA', 'GBR', 'DEU', 'FRA', 'CAN'],
        'Western Europe': ['GBR', 'FRA', 'DEU', 'ESP', 'ITA'],
        'Eastern Europe': ['RUS', 'POL', 'UKR', 'ROU'],
        'Middle East': ['SAU', 'IRN', 'TUR', 'EGY', 'IRQ'],
        'Other': ['AUS', 'NZL']
    }
    
    # Coordinates for region centers (for bubble map)
    REGION_COORDS = {
        'East Asia': {'lat': 35.0, 'lon': 115.0, 'name': 'East Asia'},
        'Southeast Asia': {'lat': 10.0, 'lon': 105.0, 'name': 'Southeast Asia'},
        'South Asia': {'lat': 20.0, 'lon': 78.0, 'name': 'South Asia'},
        'Asia': {'lat': 30.0, 'lon': 100.0, 'name': 'Asia'},
        'Asia (Other)': {'lat': 45.0, 'lon': 90.0, 'name': 'Asia (Other)'},
        'Latin America': {'lat': -10.0, 'lon': -60.0, 'name': 'Latin America'},
        'Africa': {'lat': 0.0, 'lon': 20.0, 'name': 'Africa'},
        'Sub-Saharan Africa': {'lat': -5.0, 'lon': 25.0, 'name': 'Sub-Saharan Africa'},
        'Europe/North America': {'lat': 50.0, 'lon': -10.0, 'name': 'Europe/North America'},
        'Western Europe': {'lat': 48.0, 'lon': 5.0, 'name': 'Western Europe'},
        'Eastern Europe': {'lat': 52.0, 'lon': 30.0, 'name': 'Eastern Europe'},
        'Middle East': {'lat': 28.0, 'lon': 45.0, 'name': 'Middle East'},
        'Other': {'lat': -25.0, 'lon': 135.0, 'name': 'Other'}
    }
    
    def __init__(self, predictions_df):
        """
        Initialize the visualizer with predictions DataFrame.
        
        Args:
            predictions_df (pd.DataFrame): DataFrame with region predictions
        """
        self.predictions_df = predictions_df
        self.region_summary = None
    
    def prepare_data(self):
        """
        Prepare data for visualization.
        
        Returns:
            pd.DataFrame: Prepared data with coordinates
        """
        # Get region counts
        self.region_summary = self.predictions_df.groupby('detailed_region').agg({
            'first_name': 'count',
            'confidence': 'mean'
        }).rename(columns={'first_name': 'count'}).reset_index()
        
        # Add coordinates
        self.region_summary['lat'] = self.region_summary['detailed_region'].apply(
            lambda x: self.REGION_COORDS.get(x, {}).get('lat', 0)
        )
        self.region_summary['lon'] = self.region_summary['detailed_region'].apply(
            lambda x: self.REGION_COORDS.get(x, {}).get('lon', 0)
        )
        
        # Calculate percentage
        total = self.region_summary['count'].sum()
        self.region_summary['percentage'] = (self.region_summary['count'] / total * 100).round(2)
        
        return self.region_summary
    
    def create_bubble_map(self, output_path='world_map_distribution.html'):
        """
        Create an interactive bubble map showing distribution by region.
        
        Args:
            output_path (str): Path to save the HTML file
            
        Returns:
            go.Figure: Plotly figure object
        """
        if self.region_summary is None:
            self.prepare_data()
        
        # Create the figure
        fig = go.Figure()
        
        # Add bubbles for each region
        fig.add_trace(go.Scattergeo(
            lon=self.region_summary['lon'],
            lat=self.region_summary['lat'],
            text=self.region_summary.apply(
                lambda row: f"<b>{row['detailed_region']}</b><br>" +
                           f"Count: {row['count']}<br>" +
                           f"Percentage: {row['percentage']}%<br>" +
                           f"Avg Confidence: {row['confidence']:.2f}",
                axis=1
            ),
            mode='markers+text',
            marker=dict(
                size=self.region_summary['count'] * 10,  # Scale bubble size
                color=self.region_summary['count'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Count"),
                line=dict(width=1, color='white'),
                sizemode='diameter',
                sizemin=10
            ),
            textposition='top center',
            textfont=dict(size=10, color='black', family='Arial Black'),
            name='Regions',
            hoverinfo='text'
        ))
        
        # Update layout
        fig.update_layout(
            title={
                'text': '<b>Geographical Distribution of Students by Region</b>',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20}
            },
            geo=dict(
                projection_type='natural earth',
                showland=True,
                landcolor='rgb(243, 243, 243)',
                coastlinecolor='rgb(204, 204, 204)',
                showocean=True,
                oceancolor='rgb(230, 245, 255)',
                showcountries=True,
                countrycolor='rgb(204, 204, 204)',
                showlakes=True,
                lakecolor='rgb(230, 245, 255)',
            ),
            height=700,
            margin=dict(l=0, r=0, t=80, b=0)
        )
        
        # Save to HTML
        fig.write_html(output_path)
        print(f"Interactive map saved to {output_path}")
        
        return fig
    
    def create_choropleth_map(self, output_path='world_map_choropleth.html'):
        """
        Create a choropleth map showing distribution by countries.
        
        Args:
            output_path (str): Path to save the HTML file
            
        Returns:
            go.Figure: Plotly figure object
        """
        if self.region_summary is None:
            self.prepare_data()
        
        # Expand regions to countries
        country_data = []
        for _, row in self.region_summary.iterrows():
            region = row['detailed_region']
            countries = self.REGION_TO_COUNTRIES.get(region, ['USA'])
            
            # Distribute count across countries in the region
            count_per_country = row['count'] / len(countries)
            
            for country_code in countries:
                country_data.append({
                    'country_code': country_code,
                    'count': count_per_country,
                    'region': region
                })
        
        country_df = pd.DataFrame(country_data)
        
        # Aggregate by country (in case of overlaps)
        country_df = country_df.groupby('country_code').agg({
            'count': 'sum',
            'region': 'first'
        }).reset_index()
        
        # Create choropleth map
        fig = px.choropleth(
            country_df,
            locations='country_code',
            color='count',
            hover_name='country_code',
            hover_data={'count': ':.1f', 'region': True},
            color_continuous_scale='YlOrRd',
            title='<b>Geographical Distribution Heat Map</b>'
        )
        
        fig.update_layout(
            geo=dict(
                showframe=False,
                showcoastlines=True,
                projection_type='natural earth'
            ),
            height=700,
            title_x=0.5
        )
        
        # Save to HTML
        fig.write_html(output_path)
        print(f"Choropleth map saved to {output_path}")
        
        return fig
    
    def create_bar_chart(self, output_path='region_distribution_bar.html'):
        """
        Create a bar chart showing distribution by region.
        
        Args:
            output_path (str): Path to save the HTML file
            
        Returns:
            go.Figure: Plotly figure object
        """
        if self.region_summary is None:
            self.prepare_data()
        
        # Sort by count
        df_sorted = self.region_summary.sort_values('count', ascending=True)
        
        fig = go.Figure(data=[
            go.Bar(
                y=df_sorted['detailed_region'],
                x=df_sorted['count'],
                orientation='h',
                marker=dict(
                    color=df_sorted['count'],
                    colorscale='Viridis',
                    showscale=True
                ),
                text=df_sorted['count'],
                textposition='auto',
                hovertemplate='<b>%{y}</b><br>Count: %{x}<br><extra></extra>'
            )
        ])
        
        fig.update_layout(
            title='<b>Distribution of Students by Region</b>',
            xaxis_title='Number of Students',
            yaxis_title='Region',
            height=max(400, len(df_sorted) * 50),
            showlegend=False,
            title_x=0.5
        )
        
        fig.write_html(output_path)
        print(f"Bar chart saved to {output_path}")
        
        return fig
    
    def create_all_visualizations(self, output_dir='.'):
        """
        Create all visualizations.
        
        Args:
            output_dir (str): Directory to save the visualizations
        """
        import os
        
        print("Creating visualizations...")
        print("=" * 50)
        
        # Prepare data
        self.prepare_data()
        
        # Print summary
        print("\nRegion Summary:")
        print(self.region_summary[['detailed_region', 'count', 'percentage', 'confidence']])
        print("=" * 50)
        
        # Create visualizations
        bubble_path = os.path.join(output_dir, 'world_map_distribution.html')
        choropleth_path = os.path.join(output_dir, 'world_map_choropleth.html')
        bar_path = os.path.join(output_dir, 'region_distribution_bar.html')
        
        self.create_bubble_map(bubble_path)
        self.create_choropleth_map(choropleth_path)
        self.create_bar_chart(bar_path)
        
        print("\n" + "=" * 50)
        print("All visualizations created successfully!")
        print(f"1. Bubble Map: {bubble_path}")
        print(f"2. Choropleth Map: {choropleth_path}")
        print(f"3. Bar Chart: {bar_path}")
        print("=" * 50)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python visualize_map.py <predictions_csv>")
        sys.exit(1)
    
    predictions_csv = sys.argv[1]
    predictions_df = pd.read_csv(predictions_csv)
    
    visualizer = WorldMapVisualizer(predictions_df)
    visualizer.create_all_visualizations()
